"""Numerical G0 acceptance for data alignment and the E10 E14 model interface."""
from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from data import case_input, prepare, raw_pair, samples
from delta_fusion import DeltaFusionClassifier
from model import GLOBAL_PREFIXES, RDeltaFusion, Teacher, weighted_pool
from settings import DHW, FLEXICT, GRID, PROTOCOL, RESULTS, SEEDS, append_summary, atomic_json, read_json, require, sha256, state
from views import prepare_pair


def global_sha(model):
    fingerprint = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith(GLOBAL_PREFIXES):
            fingerprint.update(name.encode())
            fingerprint.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return fingerprint.hexdigest()


def preprocessing(fit, device):
    normal = next(s for s in fit if s['bounds'] == [[0, n] for n in DHW])
    asymmetric = next(s for s in fit if any(lo != size-hi for (lo, hi), size in zip(s['bounds'], DHW)))
    record = {}
    for name, sample in (('full_crop', normal), ('asymmetric_native_padding', asymmetric)):
        raw = raw_pair(sample)
        inp, weights = case_input(sample, device, raw=raw)
        crop = tuple(slice(lo, hi) for lo, hi in sample['bounds'])
        padded = [np.full(DHW, -1000., np.float32) for _ in raw]
        for full, cropped in zip(padded, raw):
            full[crop] = cropped
        reference = prepare_pair(*padded, sample['bounds'], device)
        masked = torch.ones(DHW, device=device, dtype=torch.bool)
        masked[crop] = False
        flips = (-1, -2)
        flipped, region = case_input(sample, device, raw=raw, flips=flips)
        for tensor, expected in ((inp, reference), (flipped, inp.flip(flips)), (region, weights.flip(flips))):
            torch.testing.assert_close(tensor, expected, atol=0, rtol=0)
        require(torch.count_nonzero(inp[2, 0][masked]).item() == 0
                and torch.count_nonzero(flipped[2, 0][masked.flip(flips)]).item() == 0,
                'HU Delta padding is not zero')
        require(torch.equal(weights, torch.as_tensor(sample['weights'][0], device=device)), 'unaligned patch weights')
        record[name] = {'case_id': sample['case_id'], 'bounds': sample['bounds'],
                        'e10_clean_max_abs': 0, 'mirrored_full_grid_max_abs': 0, 'delta_padding': 0}
    sample = asymmetric
    raw = raw_pair(sample)
    delta_only = raw.copy()
    delta_only[1] = raw[0] + 120.
    prepared, _ = prepare(delta_only, sample['bounds'], sample['weights'], device, seed=123, flips=())
    # Verify HU Delta is computed from the augmented HU tensors, independently of normalized views.
    from data import legacy
    rng = np.random.default_rng(123)
    rng.random(2)
    pair = legacy.image_effects(torch.as_tensor(delta_only, device=device)[None], rng, 1.5)
    want = ((pair[0, 1] - pair[0, 0]) / 2000.).clamp(-2., 2.)
    torch.testing.assert_close(prepared[2, 0][crop], want, atol=0, rtol=0)
    xy_bounds = [[0, 224], [2, 157], [1, 156]]
    raw = raw_pair(normal)[:, :, 2:157, 1:156].copy()
    occupancy = torch.zeros((1, 1, *DHW), dtype=torch.float32)
    occupancy[:, :, 2:19, 8:35, 9:24] = 1.
    aorta = F.avg_pool3d(occupancy, 16)[0, 0]
    weights = torch.stack((aorta, aorta)).numpy()
    base, _ = prepare(raw, xy_bounds, weights, device, flips=())
    flipped, region = prepare(raw, xy_bounds, weights, device, flips=(-1, -2))
    torch.testing.assert_close(flipped, base.flip((-1, -2)), atol=0, rtol=0)
    torch.testing.assert_close(region, F.avg_pool3d(occupancy.flip((-1, -2)), 16)[0, 0].to(device),
                               atol=0, rtol=0)
    record['synthetic_asymmetric_xy'] = {'bounds': xy_bounds, 'images_delta_and_roi_max_abs': 0}
    return record, [normal, asymmetric]


@torch.inference_mode()
def check_models(fit, device):
    inputs, rois = (torch.stack(values) for values in zip(*(case_input(s, device) for s in fit)))
    n, s, d = inputs.unbind(1)
    config = read_json(PROTOCOL)
    checks = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        original = DeltaFusionClassifier(pretrained=True)
        fingerprint = global_sha(original)
        original.to(device).eval()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            expected = original(n, s, d).float()
        del original
        equal = {}
        for group, features in config['groups'].items():
            torch.manual_seed(seed)
            model = RDeltaFusion(features, pretrained=True)
            require(global_sha(model) == fingerprint, f'{group} differs from E10 global initialization')
            model.to(device).eval()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                evidence = model.evidence(n, s, d, rois, diagnostics=True)
                logits, base, local = model.logits(evidence)
                torch.testing.assert_close(base, expected, atol=0, rtol=0)
                torch.testing.assert_close(logits, expected, atol=0, rtol=0)
                require(torch.count_nonzero(local).item() == 0, 'local residual does not start at zero')
                if model.has_absolute:
                    require(torch.min(evidence.delta_gap).item() > 0, 'absolute differences duplicate regional means')
            equal[group] = {'base_max_abs_difference': 0, 'initial_residual_max_abs': 0}
        checks[str(seed)] = {'official_e10_global_sha256': fingerprint, 'groups': equal}
    model.eval()
    grids = []
    hook = model.backbone.patch_embed_3D.register_forward_hook(lambda _m, _a, output: grids.append(list(output.shape[1:4])))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        feat = model.backbone(n, is_training=True)
        cls = model.backbone(n, is_training=False)
        torch.testing.assert_close(cls, feat['x_norm_clstoken'], rtol=0, atol=0)
    hook.remove()
    require(grids == [list(GRID), list(GRID)], f'incorrect physical patch grid {grids}')
    sample_drop = sorted({float(block.sample_drop_ratio) for block in model.backbone.blocks})
    stochastic = {name: module.p for name, module in model.backbone.named_modules()
                  if isinstance(module, torch.nn.Dropout) and module.p}
    require(sample_drop == [.2] and stochastic == {}, 'backbone stochastic configuration differs from inspected source')
    model.train()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        gpu = torch.cuda.get_rng_state(device)
        base_a = model.evidence(n, s, d, rois)
        with torch.random.fork_rng(devices=[device.index]):
            torch.cuda.set_rng_state(gpu, device)
            base_a_repeat = model.evidence(n, s, d, rois)
        base_b = model.evidence(n, s, d, rois)
        torch.testing.assert_close(base_a.base, base_a_repeat.base, rtol=0, atol=0)
        require(not torch.equal(base_a.base, base_b.base), 'expected backbone training stochastic depth')
        stable1, _, _ = model.logits(base_a, dropout=False)
        stable2, _, _ = model.logits(base_a, dropout=False)
        torch.testing.assert_close(stable1, stable2, rtol=0, atol=0)
    teacher = Teacher().to(device).eval().requires_grad_(False)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        full_teacher_roi = torch.stack((rois, rois), dim=1)
        _, v = teacher.roi(s, full_teacher_roi)
        exact = weighted_pool(rois, feat['x_norm_patchtokens'], feat['x_norm_patchtokens'], False, False)[0]
    require(v.shape == (len(n), 864) and v.dtype == exact.dtype == torch.float32,
            'Teacher ROI interface does not match student')
    return {'common_global_initialization': checks, 'grid_dhw': list(GRID), 'patch_count': 1400,
            'embedding': 864, 'global': 1792, 'seed_synchronized_train_backbone': True,
            'stochastic_depth_rate': sample_drop, 'backbone_dropout_nonzero': stochastic,
            'deterministic_head_replay': True, 'evaluation_interface_equal': True, 'teacher_roi_fp32': True}


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device('cuda:0')
    require(torch.cuda.is_bf16_supported() and torch.cuda.device_count() == 1, 'preflight requires one BF16 PPU')
    spatial, fit = preprocessing(samples('train'), device)
    model = check_models(fit, device)
    output = RESULTS / 'model_preflight.json'
    atomic_json(output, {'status': 'PASS', 'preprocessing': spatial, 'model': model,
                         'protocol_sha256': sha256(PROTOCOL), 'official_weight_sha256': sha256(FLEXICT)})
    append_summary('模型与物理空间数值核验',
                   '官方 FlexiCT 输出 14×10×10、1400 个 Patch、864 维。两 seed 的各组全局初始化与 E10 完全一致。'
                   '零残差起点、E10 无增强输入、非对称填充、HU Delta 零填充与 XY 软 Token 翻转均逐元素一致。'
                   '保留随机深度 0.2，两视图复用对应抽样；一致性头关闭 Dropout。')
    state('PREFLIGHT_PASS', model_preflight_sha256=sha256(output))
    print(output, flush=True)
