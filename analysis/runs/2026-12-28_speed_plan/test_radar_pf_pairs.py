"""Same check as test_radar_pf.py on another seed, also counting (caster, target) pairs within reach,
so the ship-hit path is known to be exercised (CPU, 16 envs x 300 steps)."""
import math
import os
import sys

for l in open('/tmp/vms/env.txt'):
    k, _, v = l.strip().partition('=')
    if k:
        os.environ[k] = v
sys.path.insert(0, '/tmp/vms/x/y/Python')
sys.path.insert(0, '/tmp/vms')
os.chdir('/tmp/vms/x/y/Python')
import torch  # noqa: E402

torch.set_num_threads(4)
import config as cfg  # noqa: E402
import vessel_gym as vg  # noqa: E402
import radar_pf  # noqa: E402

radar_pf.install(vg)
env = vg.VesselBatchEnv(num_envs=16, n_vessels=16, device='cpu', seed=7, ring_scale=1.0, crossing=0,
                        risk_range=cfg.COMM_RANGE, reward_range=cfg.REWARD_RANGE or cfg.COMM_RANGE)
env.reset()
g = torch.Generator().manual_seed(1)
reach = vg.RADAR_RANGE + math.hypot(vg.SHIP_HALF_LEN, vg.SHIP_HALF_BEAM) + 1.0
pairs = diff = 0
for s in range(300):
    d = torch.cdist(env.pos, env.pos)
    pairs += int((d <= reach).sum() - 16 * 16)
    diff += int(not torch.equal(env._radar_orig(), env._radar()))
    env.step(torch.rand(16, 16, 2, generator=g) * 2 - 1)
print('steps 300 diff', diff, 'near pairs total', pairs, 'avg per step', pairs / 300)
