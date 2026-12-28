"""Compare prototype radar with the original on states from a short random-action rollout (CPU)."""
import os
import sys
import time

for line in open('/tmp/vms/env.txt'):
    k, _, v = line.strip().partition('=')
    if k:
        os.environ[k] = v
PY = '/tmp/vms/x/y/Python'
sys.path.insert(0, PY)
sys.path.insert(0, '/tmp/vms')
os.chdir(PY)
import torch  # noqa: E402

torch.set_num_threads(4)
import config as cfg  # noqa: E402
import vessel_gym as vg  # noqa: E402
import radar_pf  # noqa: E402

radar_pf.install(vg)
E = int(sys.argv[1]) if len(sys.argv) > 1 else 32
env = vg.VesselBatchEnv(num_envs=E, n_vessels=16, device='cpu', seed=43, ring_scale=1.0, crossing=0,
                        risk_range=cfg.COMM_RANGE,
                        reward_range=(cfg.REWARD_RANGE if cfg.REWARD_RANGE is not None else cfg.COMM_RANGE))
env.reset()
g = torch.Generator().manual_seed(0)
n_diff, n_cmp, t_o, t_p, hits = 0, 0, 0.0, 0.0, 0
for step in range(400):
    t0 = time.perf_counter(); ro = env._radar_orig(); t1 = time.perf_counter(); rp = env._radar(); t2 = time.perf_counter()
    t_o += t1 - t0; t_p += t2 - t1
    n_cmp += 1
    hits += int((ro < 0.5).sum())
    if not torch.equal(ro, rp):
        n_diff += 1
        if n_diff <= 3:
            d = (ro - rp).abs()
            print(f'step {step}: {int((ro != rp).sum())} elements differ, max |d| {float(d.max()):.3g}')
    act = torch.rand(E, 16, 2, generator=g) * 2 - 1
    env.step(act)
print(f'radar compared {n_cmp} steps (E={E}): differing steps {n_diff}; ray hits (value<0.5) {hits}; '
      f'time orig {t_o:.2f}s vs prefilter {t_p:.2f}s')
