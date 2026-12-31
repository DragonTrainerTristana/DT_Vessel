"""test_fast_radar.py — VESSEL_FAST 의 '먼 배 미리 거르기' 레이더 == 원래 레이더 (비트동일, 2026-12-31).

왜 따로 있나: test_sim_equiv 처럼 리셋 직후 수십 스텝만 굴리면 레이더 거리 안에 배 쌍이 하나도 없어, 거르기를 일부러
틀리게 고쳐도 통과한다(실측). 그래서 배를 좁은 곳에 모으고, 닿을 듯 말 듯한 경계 거리에도 놓고 직접 비교한다.
마지막에 거리를 일부러 줄인 거르기가 '다름'으로 잡히는지 확인한다(검사 자체의 검사).
  python verify/test_fast_radar.py        # cuda 있으면 cuda, 없으면 cpu
"""
import inspect
import math
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

import vessel_gym as vg  # noqa: E402

N = 16
REACH = vg.RADAR_RANGE + math.hypot(vg.SHIP_HALF_LEN, vg.SHIP_HALF_BEAM)


def radar(env, fast, fn=None):
    vg._cfg.FAST = fast
    return (fn or vg.VesselBatchEnv._radar)(env)


def scenes(E, dev):
    """(이름, pos [E,N,2], heading [E,N])"""
    g = torch.Generator().manual_seed(0)
    hdg = torch.rand(E, N, generator=g) * 360 - 180
    for side in (1.0, 20.0, 80.0, 150.0, 400.0):          # 1 m = 전부 겹침, 400 m = 드문드문
        yield f'{side:g} m 안에 모음', (torch.rand(E, N, 2, generator=g) - 0.5) * side, hdg
    # 경계: 0번 배 둘레에 나머지를 [반경 - 3, 닿는 거리 + 3] 에 놓고 뱃머리·옆구리를 0번 쪽으로
    r = vg.RADAR_RANGE - 3 + torch.rand(E, N, generator=g) * (REACH - vg.RADAR_RANGE + 6)
    th = torch.rand(E, N, generator=g) * 2 * math.pi
    pos = torch.stack([r * torch.sin(th), r * torch.cos(th)], -1)
    pos[:, 0] = 0
    yield '경계 거리(뱃머리 향함)', pos, th * 180 / math.pi
    yield '경계 거리(옆구리 향함)', pos, th * 180 / math.pi + 90
    line = torch.arange(N)[None, :, None] * torch.tensor([200.0, 0.0])
    yield '서로 안 보임', line.expand(E, N, 2).clone(), hdg


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    src = inspect.getsource(vg.VesselBatchEnv._radar)
    bad_src = src.replace('math.hypot(SHIP_HALF_LEN, SHIP_HALF_BEAM) + 1.0', '0.0')
    assert bad_src != src, '거르기 거리 식을 못 찾음 - 이 검사를 코드에 맞게 고칠 것'
    ns = dict(vars(vg))
    exec(textwrap.dedent(bad_src), ns)
    caught = 0
    for E in (1, 128):
        env = vg.VesselBatchEnv(num_envs=E, n_vessels=N, device=dev, seed=0, crossing=0, reward_range=200.0)
        env.reset()
        for name, pos, hdg in scenes(E, dev):
            env.pos, env.heading = pos.to(env.pos), hdg.to(env.heading)
            a, b = radar(env, False), radar(env, True)
            seen = int((a < 0.5).sum())
            assert torch.equal(a, b), f'E={E} {name}: {int((a != b).sum())}칸 다름'
            caught += int((a != radar(env, True, ns['_radar'])).sum())
            print(f'  같음  E={E:3d} {name}: 레이더 {a.numel()}칸 (뭔가 보인 칸 {seen})')
    assert caught > 0, '일부러 틀리게 한 거르기를 못 잡음 - 검사가 무의미'
    print(f'ALL PASS ({dev}) - 켬 == 끔. 일부러 배 길이를 뺀 거르기는 {caught}칸에서 잡힘')


if __name__ == '__main__':
    main()
