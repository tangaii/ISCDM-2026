"""Independent Aorta classifier on an immutable full DeltaFusion member."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

from model import RDeltaFusion, project, weighted_pool
from settings import RESULTS, read_json, require, sha256, drop


def base_reference(group, seed, fold=None):
    audit = read_json(RESULTS/'audit.json')
    if group == 'G6A':
        return audit['references'][f'{fold or "full"}/G1/{seed}']
    require(group == 'G6B' and fold is None and seed in (503,1208,2026), 'unknown frozen-base member')
    record = audit['system_c']['data'][f'classifier_{(503,1208,2026).index(seed)}']
    return {**record, 'group':'System C','seed':seed,'fold':None,
            'config_sha256':audit['system_c']['config_sha256']}


def state_digest(state):
    value = hashlib.sha256()
    for name, tensor in state.items():
        value.update(name.encode())
        value.update(memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return value.hexdigest()


class LocalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.ncct = project()
        self.scta = project()
        self.classifier = nn.Sequential(nn.LayerNorm(384), nn.Linear(384,128),
                                        nn.GELU(), nn.Dropout(.15), nn.Linear(128,1))
    def forward(self, n, s):
        left, right = self.ncct(n), self.scta(s)
        return self.classifier(torch.cat((left, right, torch.zeros_like(left)), dim=1)).squeeze(1).float()


class FrozenLocal(nn.Module):
    def __init__(self, reference):
        super().__init__()
        path = Path(reference['path'])
        require(path.resolve(strict=True) == path and sha256(path) == reference['sha256'], 'incorrect frozen base weight')
        payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if reference['group'] == 'G1':
            config = payload['config']
            require((config['group'],config['seed'],config['fold'],payload['step']) ==
                    ('G1',reference['seed'],reference['fold'],reference['step'])
                    and config['fit_case_ids_sha256'] == reference['fit_ids_sha256']
                    and sha256(path.with_name('config.json')) == reference['config_sha256'], 'incorrect E14 base lineage')
        else:
            require(payload['signature']['seed'] == reference['seed'], 'incorrect System C seed')
        self.base = RDeltaFusion()
        self.base.load_state_dict(payload['model'], strict=True)
        self.base.eval().requires_grad_(False)
        del payload
        drop(path)
        self.base_initial_sha256 = state_digest(self.base.state_dict())
        self.local = LocalHead()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def verify_frozen(self):
        require(not any(m.training for m in self.base.modules())
                and all(not p.requires_grad and p.grad is None for p in self.base.parameters()),
                'frozen base mode or gradients changed')
        value = state_digest(self.base.state_dict())
        require(value == self.base_initial_sha256, 'frozen base state bytes changed')
        return value

    @torch.no_grad()
    def encode_pair(self, ncct, scta, delta_hu):
        return self.base.encode_pair(ncct, scta, delta_hu)

    def components_from_pair(self, encoded, weights, local_seed=None):
        with torch.no_grad():
            global_logit = self.base.logits(self.base.pool_evidence(encoded, None), dropout=False)[1]
            n, s = weighted_pool(weights, encoded[2], encoded[3])
        if local_seed is None:
            return global_logit, self.local(n,s)
        with torch.random.fork_rng(devices=[n.device.index]):
            torch.cuda.manual_seed(local_seed)
            return global_logit, self.local(n,s)

    def components(self, ncct, scta, delta_hu, weights, local_seed=None):
        return self.components_from_pair(self.encode_pair(ncct,scta,delta_hu),weights,local_seed)
