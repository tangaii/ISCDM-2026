"""Train and evaluate E11's four full-budget FlexiCT-3D classifier arms."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from runtime import (DHW, FLEXICT, G0, LINEAGES, RUNS, VERSION, amp, atomic_json, audited, audit_path, cases,
                     checked_weights, drop, identity, json_digest, read_json, sha256, stop_signal, torch_runtime,
                     write_csv)
from classification_metrics import metrics, score
from delta_fusion import DeltaFusionClassifier, build_encoder
from views import AIR, as_slices, pair_augment, prepare_pair

ARMS = ("G2-B", "G2-C", "G2-D", "G2-E")
DOMAINS = ("V5", "G3-A")
VALIDATE = (200, 400, 600, 800)


class DomainDeltaFusion(DeltaFusionClassifier):
    def encode(self, view):
        return self.backbone(view, is_training=True)["x_norm_clstoken"]

    def classify_encoded(self, plain_cls, synthetic, delta):
        base = torch.cat((plain_cls, self.encode(synthetic)), dim=1)
        enhancement = self.delta_projection(self.delta_pool(delta).flatten(1)) * self.delta_gate(base)
        return self.head(torch.cat((base, enhancement), dim=1)).squeeze(1)

    def two_domains(self, plain, first, first_delta, second, second_delta):
        plain_cls = self.encode(plain)
        return (self.classify_encoded(plain_cls, first, first_delta),
                self.classify_encoded(plain_cls, second, second_delta))


class NCCTClassifier(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = build_encoder(pretrained)
        self.head = nn.Sequential(nn.LayerNorm(864), nn.Linear(864, 256), nn.GELU(),
                                  nn.Dropout(0.35), nn.Linear(256, 1))

    def forward(self, plain):
        return self.head(self.backbone(plain, is_training=True)["x_norm_clstoken"]).squeeze(1)


def build_model(arm, pretrained):
    return NCCTClassifier(pretrained) if arm == "G2-E" else DomainDeltaFusion(pretrained)


def load_model(path, device, expected=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    sig = state["signature"]
    if expected is not None and sig != expected:
        raise ValueError(f"checkpoint provenance mismatch: {path}")
    model = build_model(sig.get("arm"), False)
    model.load_state_dict(state["model"], strict=True)
    drop(path)
    return model.to(device).eval(), sig


def normalize(hu, upper, pad):
    clipped = hu.clamp(AIR, upper)
    std, mean = torch.std_mean(clipped, correction=0)
    scaled = (clipped - mean) / std.clamp_min(1e-6)
    return F.pad(scaled, pad, value=float(scaled.amin().detach())).unsqueeze(0)


def prepare_domains(arrays, bounds, device, seed=None, spacing_z=1.5):
    if len(arrays) == 2:
        return tuple(prepare_pair(*arrays, bounds, device, seed, spacing_z).unbind(0))
    cropped = np.stack([view[as_slices(bounds)] for view in arrays])
    pair = torch.from_numpy(cropped).unsqueeze(0).to(device=device, dtype=torch.float32)
    if seed is not None:
        pair = pair_augment(pair, np.random.default_rng(seed), device, spacing_z)
    plain, *synthetics = pair[0].unbind(0)
    pad = tuple(v for (start, end), size in reversed(list(zip(bounds, DHW)))
                for v in (start, size - end))
    inputs = [normalize(plain, 1000.0, pad)]
    for synthetic in synthetics:
        delta = ((synthetic - plain) / 2000.0).clamp(-2.0, 2.0)
        inputs.extend((normalize(synthetic, 3000.0, pad), F.pad(delta, pad).unsqueeze(0)))
    return tuple(inputs)


def load_samples(split, domains):
    source = audited(split, "NCCT")
    peers = {domain: audited(split, domain) for domain in domains}
    samples = []
    for row in cases(split):
        case = row["id"]
        plain = source[case]
        views = {"NCCT": plain["cache"]["path"]}
        for domain, registry in peers.items():
            recorded = registry[case]
            if (recorded["bounds"], recorded["source"], recorded["label"]) != (
                    plain["bounds"], plain["source"], int(row["label"])):
                raise ValueError(f"mismatched physical pair {split}/{case}/{domain}")
            views[domain] = recorded["cache"]["path"]
        samples.append((row, views, plain["bounds"], plain["spacing_z"]))
    return samples


def read_inputs(sample, domains, device, seed=None):
    _, views, bounds, spacing = sample
    paths = [views[key] for key in ("NCCT", *domains)]
    arrays = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
    return prepare_domains(arrays, bounds, device, seed, spacing)


def js_divergence(left, right):
    left = left.float()
    right = right.float()
    log_p = torch.stack((F.logsigmoid(-left), F.logsigmoid(left)), dim=1)
    log_q = torch.stack((F.logsigmoid(-right), F.logsigmoid(right)), dim=1)
    log_m = torch.logaddexp(log_p, log_q) - np.log(2.0)
    return 0.5 * ((log_p.exp() * (log_p - log_m)).sum(1)
                  + (log_q.exp() * (log_q - log_m)).sum(1))


@torch.inference_mode()
def predict(model, samples, domains, device):
    model.eval()
    preds = {domain: [] for domain in domains or ("NCCT",)}
    for sample in samples:
        inp = read_inputs(sample, domains, device)
        with amp(device):
            batch = [x[None] for x in inp]
            logits = model.two_domains(*batch) if len(domains) == 2 else (model(*batch),)
        for output, logit in zip(preds.values(), logits):
            z = float(logit.float().item())
            p = float(expit(np.float64(z)))
            row = sample[0]
            output.append({"case_id": row["id"], "label": int(row["label"]), "probability": p,
                           "predicted_label_0_5": int(p >= .5), "logit": z})
    return preds


def calculate(rows):
    return metrics([row["label"] for row in rows], [row["probability"] for row in rows])


def disagreement(preds):
    if len(preds) != 2:
        return None
    raw = list(preds.values())
    p, q = [np.asarray([r["probability"] for r in domain], dtype=np.float64) for domain in raw]
    z0, z1 = [torch.tensor([r["logit"] for r in domain], dtype=torch.float32) for domain in raw]
    return {"mean_abs_probability": float(np.abs(p-q).mean()), "opposite_class_count": int(((p>=.5)!=(q>=.5)).sum()),
            "mean_js": float(js_divergence(z0,z1).mean().item())}


def save_checkpoint(path, payload):
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as file:
        torch.save(payload, file)
        file.flush()
        import os
        os.fdatasync(file.fileno())
    temp.replace(path)
    drop(path)


def settings(args, domains, device):
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("formal E11 training requires BF16 PPU")
    training_lineages = {d: LINEAGES[d] if d in LINEAGES else read_json(G0/f"{d}_lineage.json")
                         for d in domains}
    return {"arm": args.arm, "train_lineages": training_lineages, "allowed_inference_domains": list(domains) or ["NCCT"],
            "lineage": training_lineages[domains[0]] if domains else {"protocol": VERSION, "domain": "NCCT"},
            "cache_manifest_sha256": {f"{split}/{d}": json_digest(read_json(audit_path(split, d))["cases"])
                                      for split in ("train","val") for d in ("NCCT", *domains)},
            "input_dhw": list(DHW), "patch_size": 16, "precision": "bf16",
            "pretrained": str(FLEXICT), "pretrained_sha256": checked_weights(("flexict",))["flexict"]["sha256"],
            "training_cohort": "Train158", "epochs": 20, "updates": 800, "validate_steps": list(VALIDATE),
            "seed": args.seed, "backbone_lr": 8e-6, "head_lr": 2e-4, "weight_decay": .05,
            "grad_clip": 1., "scheduler": "constant (E10)", "effective_batch": 4, "microbatch": args.microbatch,
            "js_weight": .10 if args.arm == "G2-D" else 0.,
            "pair_augmentation": "E10 geometry, layers and shared intensity, correlated + independent noise"}


def train(args, output, device, domains):
    stop = stop_signal()
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    fit, val = (load_samples(split, domains) for split in ("train", "val"))
    sig = settings(args, domains, device)
    atomic_json(output / "config.json", sig)
    latest = output / "latest.pt"
    model = build_model(args.arm, not latest.is_file()).to(device)
    head_params = list(model.head.parameters())
    if domains:
        head_params += [*model.delta_projection.parameters(), *model.delta_gate.parameters()]
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 8e-6},
                             {"params": head_params, "lr": 2e-4}], weight_decay=.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
    stage = {"epoch": 1, "position": 0, "step": 0, "seconds": 0., "history": [], "best": None,
             "epoch_loss": 0., "epoch_js": 0., "epoch_count": 0, "forward_calls": 0,
             "encoded_volumes": 0, "val_forward_calls": 0, "val_encoded_volumes": 0,
             "train_domain_cases": {d: 0 for d in domains or ("NCCT",)}, "eval_seconds": 0.,
             "peak_allocated_gib": 0., "peak_reserved_gib": 0.}
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["signature"] != sig:
            raise ValueError("classifier resume signature changed")
        model.load_state_dict(state["model"], strict=True)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        stage.update(state["stage"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["device_rng"], device)
        numpy_state = state["numpy_rng"]
        np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
        del state
        drop(latest)
    started = time.monotonic()
    already = stage["seconds"]
    balanced = np.random.default_rng(87119 + seed).permutation(len(fit)) % 2
    main_domain = domains[0] if domains else "NCCT"

    def update_elapsed():
        stage["seconds"] = already + time.monotonic() - started
        stage["peak_allocated_gib"] = max(stage["peak_allocated_gib"], torch.cuda.max_memory_allocated(device)/2**30)
        stage["peak_reserved_gib"] = max(stage["peak_reserved_gib"], torch.cuda.max_memory_reserved(device)/2**30)

    def snapshot():
        update_elapsed()
        nprng = np.random.get_state()
        save_checkpoint(latest, {"signature": sig, "model": model.state_dict(), "optimizer": opt.state_dict(),
                                 "scheduler": sched.state_dict(), "stage": stage, "rng": torch.get_rng_state(),
                                 "device_rng": torch.cuda.get_rng_state(device),
                                 "numpy_rng": [nprng[0], nprng[1].tolist(), *nprng[2:]]})

    def progress(status):
        update_elapsed()
        value = {"status": status, **{k:v for k,v in stage.items() if k != "history"}}
        atomic_json(output / "progress.json", value)
        print(f"{args.arm} seed{seed}: {status} epoch {stage['epoch']} step {stage['step']} {stage['seconds']:.1f}s",
              flush=True)

    for epoch in range(stage["epoch"], 21):
        model.train()
        order_seed = seed + 100003 * epoch
        order = np.random.default_rng(order_seed).permutation(len(fit))
        for pos in range(stage["position"], len(fit), 4):
            if stop:
                snapshot()
                progress("PARTIAL")
                return
            batch = order[pos:pos+4]
            opt.zero_grad(set_to_none=True)
            loss_update = torch.zeros((), device=device)
            js_update = torch.zeros((), device=device)
            for start in range(0, len(batch), args.microbatch):
                ids = batch[start:start+args.microbatch]
                selected = [domains] * len(ids)
                if args.arm == "G2-B":
                    selected = [(domains[(int(balanced[i]) + epoch - 1) % 2],) for i in ids]
                tensors = [read_inputs(fit[i], choice, device, order_seed + int(i))
                           for i,choice in zip(ids,selected)]
                inputs = [torch.stack(branch) for branch in zip(*tensors)]
                label = torch.tensor([float(fit[i][0]["label"]) for i in ids], device=device)
                with amp(device):
                    logits = model.two_domains(*inputs) if len(inputs) == 5 else (model(*inputs),)
                losses = [F.binary_cross_entropy_with_logits(z.float(), label, reduction="sum") for z in logits]
                loss = sum(losses) / (len(batch) * len(logits))
                if len(logits) == 2:
                    js = js_divergence(*logits).sum() / len(batch)
                    js_update += js.detach()
                    if args.arm == "G2-D":
                        loss = loss + .10 * js
                loss.backward()
                loss_update += loss.detach()
                calls = len(logits) + int(bool(domains))
                stage["forward_calls"] += calls
                stage["encoded_volumes"] += calls * len(ids)
                for choice in selected:
                    for domain in choice or ("NCCT",):
                        stage["train_domain_cases"][domain] += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            stage["step"] += 1
            stage["position"] = pos + len(batch)
            stage["epoch_loss"] += float(loss_update.item())
            stage["epoch_js"] += float(js_update.item())
            stage["epoch_count"] += 1
            if stage["step"] % 40 == 0:
                progress("TRAINING")
        epoch_log = {"epoch": epoch, "step": stage["step"],
                     "loss": stage["epoch_loss"]/stage["epoch_count"],
                     "train_mean_js": stage["epoch_js"]/stage["epoch_count"] if args.arm in {"G2-C", "G2-D"} else None}
        if stage["step"] in VALIDATE:
            tick = time.monotonic()
            preds = predict(model, val, domains, device)
            measures = {domain: calculate(rows) for domain, rows in preds.items()}
            stage["eval_seconds"] += time.monotonic() - tick
            calls = (1+len(domains)) * len(val)
            stage["val_forward_calls"] += calls
            stage["val_encoded_volumes"] += calls
            epoch_log["validation"] = measures
            epoch_log["disagreement"] = disagreement(preds)
            epoch_log["val_score"] = score(measures[main_domain])
            candidate = {"epoch": epoch, "steps": stage["step"], "score": epoch_log["val_score"],
                         "metrics": measures, "disagreement": epoch_log["disagreement"]}
            payload = {"signature": sig, "model": model.state_dict(), "best": candidate}
            save_checkpoint(output / f"candidate_{stage['step']:04d}.pt", payload)
            if stage["best"] is None or candidate["score"] > stage["best"]["score"]:
                stage["best"] = candidate
                for domain, rows in preds.items():
                    write_csv(output / f"val_{domain}.csv", rows)
                save_checkpoint(output / "best.pt", payload)
        stage["history"].append(epoch_log)
        stage.update(epoch=epoch+1, position=0, epoch_loss=0., epoch_js=0., epoch_count=0)
        if stage["step"] in VALIDATE or stop:
            snapshot()
        atomic_json(output/"epoch_metrics.json", stage["history"])
        if stop and epoch < 20:
            progress("PARTIAL")
            return
    if stage["step"] != 800:
        raise RuntimeError("failed to reach complete classifier budget")
    update_elapsed()
    atomic_json(output / "training.json", {"status": "COMPLETE", "epochs": 20, "fit_n": len(fit), **stage})
    progress("COMPLETE")


def evaluate(args, output, device, domains):
    tick = time.monotonic()
    best = output / "best.pt"
    checkpoint = identity(best, sha256(best))
    model, sig = load_model(best, device)
    training = read_json(output / "training.json")
    if training["step"] != 800 or sig["arm"] != args.arm:
        raise ValueError("only completed formal runs have formal development predictions")
    preds = predict(model, load_samples(args.evaluate, domains), domains, device)
    for domain, rows in preds.items():
        write_csv(output / f"{args.evaluate}_{domain}.csv", rows)
    atomic_json(output / f"{args.evaluate}_metrics.json", {
        "status": "COMPLETE", "checkpoint": checkpoint,
        "seconds": time.monotonic()-tick, "n": len(next(iter(preds.values()))),
        "metrics": {domain: calculate(rows) for domain,rows in preds.items()},
        "disagreement": disagreement(preds)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "G4-match"))
    parser.add_argument("--seed", type=int, choices=(503,1208), default=503)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--microbatch", type=int, choices=(1,2,4), default=4)
    parser.add_argument("--evaluate", choices=("test",))
    parser.add_argument("--matched-domain", choices=("V5-refined", "V5-G3A-fusion"))
    args = parser.parse_args()
    torch_runtime()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    output = RUNS / args.arm / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    if (args.arm == "G4-match") != (args.matched_domain is not None):
        parser.error("--matched-domain is required for G4-match")
    domains = {"G2-E": (), "G4-match": (args.matched_domain,)}.get(args.arm, DOMAINS)
    if args.evaluate:
        evaluate(args,output,device,domains)
    else:
        train(args,output,device,domains)


if __name__ == "__main__":
    main()
