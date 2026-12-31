#!/usr/bin/env python3
"""unity_build_check.py — Unity 실행 파일이 지금 학습 설정대로 움직이는지 잰다 (2026-12-31, build_unity.sh 가 부름).

  python unity_build_check.py <실행 파일>          지금 설정: imo 움직임 · 원통 없음 · 목표 400 m 이상 · 배마다 숫자 370개
  python unity_build_check.py <실행 파일> --old    스위치를 끈 옛 설정: 7월과 같은 움직임 · 원통 9개 · 숫자 369개

배 16척에 같은 조타를 주고, 같은 출발 상태에서 Python 시뮬레이터(vessel_gym)를 나란히 돌려 비교한다. 모델은 안 쓴다.
처음 100결정은 마구 꺾고, 그 뒤는 목표로 곧장 간다. 기준은 LIMIT 에 고정. 마지막 줄 '판정: 통과 | 불통과', 종료 코드 0 | 1.
"""
import argparse
import os
import sys
import tempfile
import time

ap = argparse.ArgumentParser()
ap.add_argument('exe')
ap.add_argument('--old', action='store_true')
ap.add_argument('--port', type=int, default=5990)
ap.add_argument('--decisions', type=int, default=1500)
A = ap.parse_args()

NEW = dict(VESSEL_DYN_PROFILE='imo', VESSEL_OBSTACLES='none', VESSEL_MIN_GOAL_DIST='400', VESSEL_RADAR_RANGE='56',
           VESSEL_MAX_STEP='45000', VESSEL_CROSSING='0', VESSEL_SPAWN_RING_SCALE='1.0', VESSEL_VESSEL_COUNT='16')
OLD = dict(VESSEL_SPEED_MULT_MIN='1', VESSEL_SPEED_MULT_MAX='1')      # 369개에는 최고 속력이 없어 1.0 m/s 로 고정(7월과 같음)
for k in [k for k in os.environ if k.startswith('VESSEL_')]:
    del os.environ[k]
os.environ.update(OLD if A.old else NEW)
TMP = tempfile.mkdtemp(prefix='unity_check_')                          # Unity 가 쓰는 결과 csv 는 임시 폴더로
os.environ.update({f'VESSEL_{n}_LOG': os.path.join(TMP, n + '.csv') for n in ('OUTCOME', 'METRIC')})

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
import numpy as np                                                     # noqa: E402
import torch                                                           # noqa: E402
import vessel_gym as vg                                                # noqa: E402  (위 환경 변수를 읽으므로 이 자리)
from mlagents_envs.environment import ActionTuple, UnityEnvironment    # noqa: E402
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel   # noqa: E402

N, WIDTH, BEND = 16, 369 if A.old else 370, 100
# 위치[m] · 방향[도] · 속력[m/s] · 타각[도] · 회전 숫자. 옛 설정은 7월 기준(80결정, 1 m · 5도)
LIMIT = dict(pos=1.0, heading=5.0 if A.old else 1.0, speed=0.01, rudder=0.5, yaw=0.02)
SPAN = 80 if A.old else 10 ** 9                                        # 이만큼마다 출발 상태를 다시 맞춤
OLD_CENTER = np.array([-17262.299, -3749.9])                           # 장면 파일 속 경기장 중심
RAY_OK, RAY_SHARE = 0.5, 0.02 if A.old else 0.001                      # 보이는 ray 중 0.5 m 넘게 틀린 비율. 옛 설정은 충돌 박스가 0.16 m 치우쳐 0.5–0.8 % 가 정상

bad = []


def item(ok, text):
    print(f"  {'통과  ' if ok else '불통과'} · {text}", flush=True)
    if not ok:
        bad.append(text)


def goal_dist(x):
    return vg.GOAL_NORM_K * x / (1.0 - x)


def put(env, i, o, vmax):
    """Unity numbers of ship i -> ship state of the Python simulator."""
    env.pos[0, i] = torch.from_numpy(o[366:368] - center)
    env.heading[0, i], env.max_speed[0, i] = float(o[364]) * 180.0, vmax
    env.speed[0, i], env.rudder[0, i] = float(o[362]) * vmax, float(o[365]) * vg.MAX_TURN_RATE


chan = EngineConfigurationChannel()
unity = UnityEnvironment(file_name=A.exe, base_port=A.port, seed=43, side_channels=[chan], timeout_wait=120,
                         log_folder=TMP, additional_args=['-batchmode', '-nographics'])
T0 = time.time()
try:
    chan.set_configuration_parameters(time_scale=100.0)
    unity.reset()
    name = list(unity.behavior_specs)[0]
    rng = np.random.default_rng(0)
    twin, eye = (vg.VesselBatchEnv(1, N, crossing=0, reward_range=56.0, dtype=torch.float64) for _ in range(2))
    slot, vmax, age, trip, begin = {}, np.ones(N), np.full(N, -1), np.zeros(N), []
    gap = {k: 0.0 for k in LIMIT}
    ends, redraw, legs, rays, wrong = [], [], [], 0, 0
    act, center, width = np.zeros((N, 2), np.float32), np.zeros(2), 0
    for t in range(A.decisions):
        ended = {}
        while True:                                                    # 결정 사이에 끝난 배는 따로 먼저 온다
            ds, ts = unity.get_steps(name)
            ended.update({int(a): (ts.obs[0][k].astype(np.float64), float(ts.reward[k])) for k, a in enumerate(ts.agent_id)})
            if len(ds):
                break
            unity.step()
        o = np.zeros((N, 370))
        width = ds.obs[0].shape[1]
        for k, a in enumerate(ds.agent_id):
            i = slot.setdefault(int(a), len(slot))
            o[i, :width] = ds.obs[0][k]
        if t == 0:
            center = OLD_CENTER if o[:, 366].mean() < -1000 else np.zeros(2)
            print(f"[{'옛 설정' if A.old else '지금 설정'}] 배 {len(ds)}척 · 배마다 숫자 {width}개 · 경기장 중심 {center.tolist()}")
            item(len(ds) == N and width == WIDTH, f"배 {len(ds)}척(기준 {N}) · 숫자 {width}개(기준 {WIDTH})")
        for a, (e, rew) in ended.items():
            i = slot[a]
            ends.append(('도착' if rew > 50 else '충돌' if rew < -200 else '시간초과', goal_dist(e[360])))
            legs.append(trip[i])
            age[i] = -1
        for i in range(N):
            v = o[i, 369] if width == 370 else 1.0
            if age[i] < 0:                                             # 새로 출발한 배
                if t and width == 370:
                    redraw.append(v != vmax[i])
                b = np.deg2rad((o[i, 364] + o[i, 361]) * 180.0)
                start = o[i, 366:368] - center
                begin.append((v, o[i, 362], goal_dist(o[i, 360]), start, start + goal_dist(o[i, 360]) * np.array([np.sin(b), np.cos(b)])))
                trip[i] = 0.0
            else:
                turn = (o[i, 364] * 180.0 - float(twin.heading[0, i]) + 180.0) % 360.0 - 180.0
                yaw = float(vg.yaw_rate_deg(twin.rudder, twin.speed, twin.max_speed)[0, i]) / vg.MAX_YAW_RATE
                now = dict(pos=np.linalg.norm(o[i, 366:368] - center - twin.pos[0, i].numpy()), heading=turn,
                           speed=o[i, 362] * v - float(twin.speed[0, i]), yaw=o[i, 363] - yaw,
                           rudder=o[i, 365] * vg.MAX_TURN_RATE - float(twin.rudder[0, i]))
                gap = {k: max(gap[k], abs(now[k])) for k in gap}
            vmax[i] = v
            if age[i] < 0 or age[i] >= SPAN:
                put(twin, i, o[i], v)
                age[i] = 0
            put(eye, i, o[i], v)
        g = (eye._radar()[0].numpy() + 0.5) * vg.RADAR_RANGE
        u = (o[:, :360] + 0.5) * vg.RADAR_RANGE
        hit = np.minimum(g, u) < vg.RADAR_RANGE - 0.1
        rays, wrong = rays + int(hit.sum()), wrong + int((hit & (np.abs(g - u) > RAY_OK)).sum())
        if t < BEND:
            if t % 25 == 0:
                act = rng.uniform(-1, 1, (N, 2)).astype(np.float32)
        else:                                                          # 목표로 곧장, 최고 추력
            act = np.stack([np.clip(o[:, 361] * 18.0, -1, 1), np.ones(N)], 1).astype(np.float32)
        order = [slot[int(a)] for a in ds.agent_id]
        unity.set_actions(name, ActionTuple(continuous=act[order]))
        before = twin.pos.clone()
        twin._apply_action(torch.from_numpy(act)[None].double())
        for _ in range(vg.SUBSTEPS):
            twin._substep()
        trip += torch.linalg.norm(twin.pos - before, dim=-1)[0].numpy()
        age += 1
        unity.step()
finally:
    unity.close()

print(f"  {A.decisions}결정 · {time.time() - T0:.0f}초 · 끝난 항해 {len(ends)}번: "
      + ' · '.join(f"{k} {sum(e[0] == k for e in ends)}" for k in ('도착', '충돌', '시간초과')))
v, s, d, p0, p1 = (np.array(x) for x in zip(*begin))
near = [max(np.linalg.norm(p[:, None] - np.array(q)[None], axis=-1).min(1)) for p, q in ((p0, vg.SPAWN_PTS_SCENE), (p1, vg.GOAL_PTS_SCENE))]
item(near[0] < 1.0 and near[1] < 1.0, f"출발점·목표점이 Python 목록과 같은 자리: 가장 큰 차이 {near[0]:.2f} · {near[1]:.2f} m(기준 1 m)")
if not A.old:
    item(d.min() >= 399.0, f"목표까지 처음 거리: 가장 가까운 것 {d.min():.0f} m(기준 400 m)")
    item(v.min() >= 0.8 and v.max() <= 1.8 and len(set(v[:N])) > N // 2, f"최고 속력 {v.min():.2f}–{v.max():.2f} m/s(기준 0.8–1.8, 배마다 다름)")
    item(len(redraw) > 0 and all(redraw), f"다시 출발할 때 최고 속력을 새로 뽑음: {sum(redraw)}/{len(redraw)}번")
    item(s.min() >= 0.195 and s.max() <= 0.505, f"출발 속력은 최고 속력의 {100 * s.min():.0f}–{100 * s.max():.0f} %(기준 20–50)")
for k, name_, unit in (('pos', '위치', 'm'), ('heading', '방향', '도'), ('speed', '속력', 'm/s'), ('rudder', '타각', '도'), ('yaw', '회전 숫자', '')):
    item(gap[k] <= LIMIT[k], f"Python 과 {name_} 차이: 가장 클 때 {gap[k]:.3f} {unit}(기준 {LIMIT[k]})".replace(' (', '('))
item(rays > 0 and wrong <= RAY_SHARE * rays, f"레이더: 물체가 보인 ray {rays}개 중 {RAY_OK} m 넘게 다른 것 {100 * wrong / max(rays, 1):.2f} %(기준 {100 * RAY_SHARE:g} %)")
got = [e[1] for e in ends if e[0] == '도착']
item(bool(got) and min(got) > vg.GOAL_REACHED - 0.1 and max(got) <= vg.GOAL_REACHED + 0.01,
     f"도착으로 치는 거리: {min(got, default=0):.2f}–{max(got, default=0):.2f} m({len(got)}번, 기준 {vg.GOAL_REACHED:.2f} m)")
print(f"  가장 긴 항해 {max(legs, default=0):.0f} m")
print('판정: 통과' if not bad else f'판정: 불통과 {len(bad)}개')
sys.exit(bool(bad))
