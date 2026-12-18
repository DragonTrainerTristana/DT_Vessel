"""cmp_ckpt.py A.pt B.pt — 가중치·Adam 상태·ValueNorm·결정 수가 비트까지 같은지 (cfg 스냅샷은 비교 안 함, 2026-12-18)."""
import sys

import torch


def flat(o, pre=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f'{pre}{k}.')
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from flat(v, f'{pre}{i}.')
    else:
        yield pre.rstrip('.'), o


a, b = (torch.load(p, map_location='cpu', weights_only=False) for p in sys.argv[1:3])   # 이 측정이 만든 파일만 엶
diff, n = [], 0
for key in ('model_state_dict', 'optimizer_state_dict', 'value_norm', 'steps'):
    fa, fb = dict(flat(a.get(key))), dict(flat(b.get(key)))
    if fa.keys() != fb.keys():
        diff.append(f'{key}: 키 다름')
        continue
    for k, x in fa.items():
        n += 1
        y = fb[k]
        same = torch.equal(x, y) if torch.is_tensor(x) and torch.is_tensor(y) else x == y
        if not same:
            if torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape and x.is_floating_point():
                d = (x.double() - y.double()).abs()
                r = d / y.double().abs().clamp_min(1e-30)
                diff.append(f'{key}.{k}[다른 원소 {int((x != y).sum())}/{x.numel()}, 최대 |차| {float(d.max()):.3g}, 최대 상대 {float(r.max()):.3g}]')
            else:
                diff.append(f'{key}.{k}')
print(('비트 같음' if not diff else '다름') + f' — 비교 {n}개, 다른 것 {len(diff)}개' + (': ' + ', '.join(diff[:8]) if diff else ''))
