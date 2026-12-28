"""Compare two scratch checkpoints: model weights, Adam state (common params), ValueNorm, CSV files."""
import filecmp
import glob
import os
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


da, db = sys.argv[1], sys.argv[2]
a = torch.load(f'{da}/m.pt', map_location='cpu', weights_only=False)
b = torch.load(f'{db}/m.pt', map_location='cpu', weights_only=False)
for key in ('model_state_dict', 'optimizer_state_dict', 'value_norm', 'steps'):
    fa, fb = dict(flat(a.get(key))), dict(flat(b.get(key)))
    common = fa.keys() & fb.keys()
    only_a, only_b = sorted(fa.keys() - fb.keys()), sorted(fb.keys() - fa.keys())
    diff = []
    for k in sorted(common):
        x, y = fa[k], fb[k]
        same = torch.equal(x, y) if torch.is_tensor(x) and torch.is_tensor(y) else x == y
        if not same:
            diff.append(k)
    print(f'{key}: common {len(common)} same {len(common) - len(diff)} diff {len(diff)} '
          f'only_{os.path.basename(da)} {len(only_a)} only_{os.path.basename(db)} {len(only_b)}')
    for k in diff[:6]:
        print('   diff', k)
    for k in only_a[:4]:
        print('   only a', k, (fa[k].shape if torch.is_tensor(fa[k]) else fa[k]))
for fa in sorted(glob.glob(f'{da}/*.csv')):
    fb = os.path.join(db, os.path.basename(fa))
    print('csv', os.path.basename(fa), 'same' if os.path.exists(fb) and filecmp.cmp(fa, fb, shallow=False) else 'DIFF')
