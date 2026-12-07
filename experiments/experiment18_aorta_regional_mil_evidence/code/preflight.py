"""Numerical, geometry, upstream replay and gradient preflight for E18."""
from __future__ import annotations

import gc
import hashlib
import json
import sys

import numpy as np
import torch

from e18_data import case_input, cohort
from e18_settings import E07, E14, E15, RESULTS, atomic_json, read_json, require, sha256, verify_protocol
from arme_model import ARME, GatedAttention, PairFeatures, global_state_sha256, masked_softmax
from e18_prediction import amp, load_model as load_e18_model, predict as predict_e18, torch_runtime


def token_order_probe():
    for path in (E10_PATH(), E07 / 'vendor/flexict'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from delta_fusion import build_encoder

    encoder = build_encoder(pretrained=False)
    patch_embed = encoder.patch_embed_3D
    convolution = patch_embed.proj
    with torch.no_grad():
        convolution.weight.zero_()
        convolution.bias.zero_()
        convolution.weight[0, 0, 0, 0, 0] = 1.0
    patch_values = torch.arange(14 * 10 * 10, dtype=torch.float32).reshape(1, 1, 14, 10, 10)
    input_volume = patch_values.repeat_interleave(16, dim=2).repeat_interleave(16, dim=3).repeat_interleave(16, dim=4)
    captured = []
    hook = patch_embed.register_forward_hook(lambda _module, _inputs, output: captured.append(output.detach().cpu()))
    with torch.no_grad():
        patch_embed(input_volume)
    hook.remove()
    embedded_grid = captured[0]
    # FlexiCT's prepare_tokens_with_masks applies this exact flatten operation
    # after PatchEmbed3D when flatten_embedding=False.
    actual = embedded_grid.flatten(1, 3)
    expected = patch_values.flatten(2).transpose(1, 2)
    require(actual.shape == (1, 1400, 864), f'official patch embedding output differs: {actual.shape}')
    require(torch.allclose(actual[:, :, :1], expected, rtol=0, atol=0.05),
            'official patch embedding DHW flatten order differs')
    mapped = actual[:, :, 0].reshape(1, 14, 10, 10)
    require(torch.allclose(mapped, patch_values[:, 0], rtol=0, atol=0.05),
            'DHW and ROI patch position mapping differs')
    del encoder, patch_embed, convolution, input_volume, captured, embedded_grid
    gc.collect()
    return {'status': 'PASS', 'module': 'official FlexiCT-3D PatchEmbed3D forward hook',
            'shape': list(actual.shape), 'flatten_order': 'D major, H next, W fastest',
            'spatial_grid': [14, 10, 10], 'patch_size': 16,
            'coordinate_impulse_check': 'PASS'}


def E10_PATH():
    from e18_settings import E10
    return E10 / 'code/classifier'


def synthetic_pair(device):
    generator = torch.Generator(device='cpu').manual_seed(118022)
    patch_n = torch.randn((1, 1400, 864), generator=generator).to(device)
    patch_s = torch.randn((1, 1400, 864), generator=generator).to(device)
    cls_n = torch.randn((1, 864), generator=generator).to(device)
    cls_s = torch.randn((1, 864), generator=generator).to(device)
    delta = torch.randn((1, 1, 224, 160, 160), generator=generator).to(device)
    weights = torch.rand((1, 14, 10, 10), generator=generator).to(device)
    weights[:, 0, :2] = 0
    weights[:, 7] = 0
    return PairFeatures(cls_n, cls_s, patch_n, patch_s, delta), weights


def mechanism_equivalence(device):
    torch.manual_seed(1180)
    model = ARME('G8', pretrained=False).to(device).eval()
    pair, weights = synthetic_pair(device)
    with torch.inference_mode():
        model.group = 'G2'
        fixed = model.local_evidence(pair, weights)
        model.group = 'G3'
        regional_zero = model.local_evidence(pair, weights, force_zero_scores=True)
        model.group = 'G8'
        hierarchical_inner_zero = model.local_evidence(pair, weights, disable_inner=True)
        hierarchical_both_zero = model.local_evidence(pair, weights, force_zero_scores=True)
    tolerance = 2e-5
    regional_error = float((fixed - regional_zero).abs().max())
    inner_error = float((regional_zero - hierarchical_inner_zero).abs().max())
    both_error = float((fixed - hierarchical_both_zero).abs().max())
    require(regional_error < tolerance and inner_error < tolerance and both_error < tolerance,
            'G3/G8 zero-score reduction identities failed')

    empty_weights = torch.zeros_like(weights)
    with torch.no_grad():
        model.local_output.bias.fill_(0.25)
    empty = model.logits(pair, empty_weights, dropout=False)
    require(torch.equal(empty[2], torch.zeros_like(empty[2])), 'empty ROI local residual must be zero')
    with torch.no_grad():
        model.local_output.bias.zero_()

    valid = torch.zeros_like(weights)
    valid[0, 3, 2, 5] = 1e-8
    mass = valid.reshape(1, 14, -1).sum(-1)
    attention = masked_softmax(torch.zeros_like(mass), mass > 0, mass)
    require(torch.isfinite(attention).all() and attention[0, 3] == 1
            and torch.count_nonzero(attention).item() == 1,
            'single-region or tiny-mass masked softmax failed')
    extreme = masked_softmax(torch.tensor([[10000., -10000.]], device=device),
                             torch.tensor([[True, False]], device=device),
                             torch.tensor([[1e-20, 0.]], device=device))
    require(torch.isfinite(extreme).all() and torch.equal(extreme, torch.tensor([[1., 0.]], device=device)),
            'extreme-score masked softmax is unstable')
    del model, pair, weights
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {'status': 'PASS', 'tolerance': tolerance,
            'G3_zero_score_vs_G2_max_abs': regional_error,
            'G8_inner_zero_vs_G3_max_abs': inner_error,
            'G8_both_zero_vs_G2_max_abs': both_error,
            'empty_roi_local_residual': 'exact zero after nonzero bias probe',
            'single_tiny_mass': 'PASS', 'extreme_attention_scores': 'PASS'}


def upstream_replay(device, sample):
    e15_code = str(E15 / 'code')
    if e15_code not in sys.path:
        sys.path.insert(0, e15_code)
    from prediction import load_model as load_e15_model, predict as predict_e15

    existing = {}
    for seed in (503, 1208):
        model, reference = load_e15_model('G1', seed, device)
        rows = predict_e15(model, [sample], device)
        expected = None
        source_path = E14 / f'runs/G2/seed{seed}/val_predictions.csv'
        import csv
        with source_path.open(encoding='utf-8-sig', newline='') as stream:
            expected = {row['case_id']: row for row in csv.DictReader(stream)}[sample['case_id']]
        actual = rows[0]
        delta = abs(float(actual['logit']) - float(expected['logit']))
        require(delta <= 1e-5, f'E15 G1 formal replay differs from audited E14 G2: {sample["case_id"]}')
        existing[str(seed)] = {'case_id': sample['case_id'], 'checkpoint_sha256': reference['sha256'],
                               'probability': actual['probability'], 'expected_probability': float(expected['probability']),
                               'max_abs_logit_difference': delta, 'status': 'PASS'}
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return existing


def real_gradient_preflight(device, sample):
    second_sample = cohort(1)[0][1]
    selected = [sample, second_sample]
    inputs = []
    for item in selected:
        raw = __import__('e18_data').raw_pair(item)
        images, weights = case_input(item, device, flips=(), raw=raw)
        inputs.append((images, weights))
    images = torch.stack([value[0] for value in inputs])
    weights = torch.stack([value[1] for value in inputs])
    labels = torch.tensor([item['row']['label'] for item in selected], dtype=torch.float32, device=device)
    torch.manual_seed(503)
    torch.cuda.manual_seed(503)
    model = ARME('G8', pretrained=True).to(device)
    e15_preflight = read_json(E15 / 'results/model_preflight.json')
    global_hash = global_state_sha256(model)
    require(global_hash == e15_preflight['initialization']['503']['global_sha256'],
            'E18 global initialization differs from E15 for seed 503')
    model.patch_attention = GatedAttention().to(device)
    initial_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    report = {'initial_global_sha256': global_hash, 'group_updates': {}}
    test_groups = ('G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8', 'G9')
    for group in test_groups:
        model.load_state_dict(initial_state, strict=True)
        model.group = group
        with torch.no_grad():
            model.local_output.weight.zero_()
            model.local_output.bias.zero_()
            for module in (getattr(model, name, None) for name in
                           ('outer_attention', 'patch_attention', 'inner_attention')):
                if module is not None:
                    module.attention_weights.weight.zero_()
                    module.attention_weights.bias.zero_()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        gradient_checks = {}
        losses = []
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                pair = model.encode_pair(images[:, 0], images[:, 1], images[:, 2])
                final, global_logit, local, details = model.logits(pair, weights, return_details=True)
                final_loss = torch.nn.functional.binary_cross_entropy_with_logits(final, labels)
                global_loss = torch.nn.functional.binary_cross_entropy_with_logits(global_logit, labels)
                loss = ((final_loss + .5 * global_loss) / 1.5
                        if model.uses_global_bce else final_loss)
            loss.backward()
            if step == 2:
                for name, parameter in model.named_parameters():
                    if any(tag in name for tag in ('attention_v.0.weight', 'attention_weights.weight')):
                        gradient_checks[name] = (float(parameter.grad.float().norm())
                                                 if parameter.grad is not None else 0.0)
                require(model.backbone.cls_token.grad is not None
                        and torch.isfinite(model.backbone.cls_token.grad).all()
                        and model.backbone.cls_token.grad.norm() > 0,
                        f'{group} did not backpropagate into FlexiCT')
                require(torch.isfinite(loss) and torch.isfinite(local).all()
                        and torch.isfinite(final).all() and torch.isfinite(global_logit).all(),
                        f'{group} produced nonfinite preflight outputs')
                if group in ('G3', 'G4', 'G7'):
                    require(any('outer_attention.attention_weights.weight' in name and value > 0
                                for name, value in gradient_checks.items()),
                            f'{group} outer attention did not learn')
                if group == 'G5':
                    require(any('patch_attention.attention_weights.weight' in name and value > 0
                                for name, value in gradient_checks.items()),
                            'G5 patch attention did not learn')
                if group in ('G8', 'G9'):
                    require(any('inner_attention.attention_weights.weight' in name and value > 0
                                for name, value in gradient_checks.items())
                            and any('outer_attention.attention_weights.weight' in name and value > 0
                                    for name, value in gradient_checks.items()),
                            f'{group} inner or outer attention did not learn')
                losses.append(float(loss.detach()))
            optimizer.step()
        report['group_updates'][group] = {
            'preflight_updates': 3, 'losses': losses,
            'global_gradient_finite': True, 'attention_gradient_norms_step3': gradient_checks,
            'global_bce': model.uses_global_bce,
        }
    del model, optimizer, images, weights, initial_state
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return report


def run():
    verify_protocol()
    torch_runtime()
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'two-card BF16 runtime is required')
    train, _ = cohort(1)
    train_sample = train[0]
    val_sample = cohort(None)[1][0]
    mapping = token_order_probe()
    equivalence = mechanism_equivalence(torch.device('cuda:0'))
    replay = upstream_replay(torch.device('cuda:0'), val_sample)
    gradients = real_gradient_preflight(torch.device('cuda:0'), train_sample)
    initialization = {}
    for seed in (503, 1208):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        model = ARME('G8', pretrained=True).to('cuda:0')
        observed = global_state_sha256(model)
        expected = read_json(E15 / 'results/model_preflight.json')['initialization'][str(seed)]['global_sha256']
        require(observed == expected, f'global initialization differs for seed {seed}')
        initialization[str(seed)] = {'global_sha256': observed, 'matches_E15': True,
                                     'local_residual_zero_init': bool(
                                         torch.count_nonzero(model.local_output.weight).item() == 0
                                         and torch.count_nonzero(model.local_output.bias).item() == 0)}
        del model
        torch.cuda.empty_cache()
    result = {
        'status': 'PASS', 'preflight_at_bjt': __import__('datetime').datetime.now(
            __import__('zoneinfo').ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        'audit_sha256': sha256(RESULTS / 'audit.json'), 'token_mapping': mapping,
        'mechanism_equivalence': equivalence, 'historical_E15_G1_replay': replay,
        'initialization': initialization, 'real_train_case_gradient_preflight': gradients,
        'validation_case_used_for_model_training': False,
    }
    atomic_json(RESULTS / 'model_preflight.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))

