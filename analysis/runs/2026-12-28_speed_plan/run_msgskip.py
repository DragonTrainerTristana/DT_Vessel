"""Scratch test (2026-12-28): does skipping the dead MessageActor change training?

Mode 'base' runs vessel_gym_train.main() unchanged. Mode 'skip' replaces MessageActor.forward
with zeros of the same shape. With COMM_LATENT=0 and AUX_LOSS_SCALE=0 (qr_ settings) the
message output is multiplied by 0 everywhere, so model weights should come out the same.
Runs on a scratch copy of the code; nothing in the repo is changed.
"""
import os
import sys
import time

mode, tag = sys.argv[1], sys.argv[2]
out = f'/tmp/vms/out_{tag}'
os.makedirs(out, exist_ok=True)
for line in open('/tmp/vms/env.txt'):
    k, _, v = line.strip().partition('=')
    if k:
        os.environ[k] = v
os.environ['VESSEL_CKPT_DIR'] = out
os.environ['VESSEL_OUT_DIR'] = out
os.environ['VESSEL_TIMING'] = '1'
PY = '/tmp/vms/x/y/Python'
sys.path.insert(0, PY)
os.chdir(PY)

import torch  # noqa: E402

torch.set_num_threads(4)
import networks  # noqa: E402

if 'radar' in mode:
    sys.path.insert(0, '/tmp/vms')
    import vessel_gym as _vg  # noqa: E402
    import radar_pf  # noqa: E402
    radar_pf.install(_vg)
if 'skip' in mode:
    def _zero_msg(self, x, goal, self_state, situation=None):
        b, n, _ = x.shape
        return x.new_zeros(b, n, self.msg_dim)
    networks.MessageActor.forward = _zero_msg

import vessel_gym_train as T  # noqa: E402

steps = sys.argv[3] if len(sys.argv) > 3 else '6144'
sys.argv = ['vessel_gym_train.py', '--arm', 'ON', '--comm_on_at', '0', '--envs', '4', '--vessels', '16',
            '--rollout', '32', '--ring', '1.0', '--crossing', '0', '--max_partners', '8', '--seed', '43',
            '--steps', steps, '--save', f'{out}/m.pt', '--csv', f'{out}/m.csv']
t0 = time.perf_counter()
T.main()
print(f'[msgskip] mode={mode} wall={time.perf_counter() - t0:.1f}s')
