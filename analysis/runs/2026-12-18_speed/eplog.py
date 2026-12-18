#!/usr/bin/env python
"""eplog.py --out X.csv -- <script.py> [args...] — 평가 스크립트를 이 프로세스에서 그대로 돌리며 끝난 에피소드마다
(배 번호, 시작 step, 끝 step, outcome) 를 적음 (2026-12-18, 저자 요청 2번 자료). 평가 코드는 안 바꿈.

step = 그 env 의 step() 호출 번호(0 부터, burn-in 포함). 시작 = 직전 종료 step + 1. 첫 에피소드(초기 리셋의 무작위 위상)는 시작 -1.
outcome = vessel_gym 코드(1 도착 · 2 선박 충돌 · 3 벽·장애물 · 4 시간초과). 클론 Python/ 에서 실행할 것(cwd 의 vessel_gym 을 씀).
"""
import argparse, os, runpy, sys

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('rest', nargs=argparse.REMAINDER)
A = ap.parse_args()
rest = A.rest[1:] if A.rest[:1] == ['--'] else A.rest
sys.path.insert(0, os.path.join(os.getcwd(), 'eval'))
sys.path.insert(0, os.getcwd())
import torch  # noqa: E402
import vessel_gym as vg  # noqa: E402

REC = []
_orig = vg.VesselBatchEnv.step


def _step(self, actions):
    out = _orig(self, actions)
    oc = out[3]
    n = getattr(self, '_eplog_n', 0)
    st = getattr(self, '_eplog_start', None)
    if st is None:
        st = torch.full(oc.shape, -1, dtype=torch.long, device=oc.device)
    term = oc != 0
    idx = term.view(-1).nonzero().view(-1)          # 호스트 동기화 1회/step (평가도 step 마다 동기화함)
    if idx.numel():
        REC.append(torch.stack([idx, st.view(-1)[idx], torch.full_like(idx, n), oc.view(-1)[idx].long()], 1).cpu())
    self._eplog_start = torch.where(term, torch.full_like(st, n + 1), st)
    self._eplog_n = n + 1
    return out


vg.VesselBatchEnv.step = _step
sys.argv = list(rest)
try:
    runpy.run_path(rest[0], run_name='__main__')
finally:
    with open(A.out, 'w', encoding='utf-8') as f:
        f.write('agent,start,end,outcome\n')
        for t in REC:
            for a, s, e, o in t.tolist():
                f.write(f'{a},{s},{e},{o}\n')
    print(f'[eplog] {sum(len(t) for t in REC)} 에피소드 → {A.out}', flush=True)
