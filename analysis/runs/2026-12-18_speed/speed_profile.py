#!/usr/bin/env python
"""speed_profile.py — 학습·평가 속도 측정 래퍼 (측정 전용, 2026-12-18).

학습·평가 파일은 안 고침. 이 프로세스 안에서만 함수를 감싸 시간을 잼(가중치·난수·출력 숫자 불변):
  --mode train : vessel_gym_train.main() 을 그대로 돌리며 Adam.step 횟수로 update 2·3·4 안에 창 3개
      W1 순수      창 앞뒤만 동기화              → 미니배치 1개(grad step 1번) ms
      W2 단계별    경계마다 동기화               → forward+loss / backward / 계측(blind·grad norm) / clip / optimizer ms
      W3 profiler  torch.profiler(CPU+CUDA)      → 구간별 CPU·GPU ms, 호스트 동기화 횟수, GPU 바쁨 비율
  --mode eval  : eval_ckpt.main() 을 그대로 돌리며 env.step 호출 수로 창 2개
      burn-in 창 [skip, skip+win) · 평가 창 [burnin+skip, burnin+skip+win) — 결정 처리량 + profiler(--noprof 면 처리량만)
결과: <out>/summary.json · prof_<창>_cpu.txt · prof_<창>_gpu.txt
"""
import argparse, bisect, functools, importlib, json, math, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['train', 'eval'], required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--win', type=int, default=128, help='train: 창당 미니배치 수 / eval: 창당 결정 수')
ap.add_argument('--skip', type=int, default=50, help='eval: 각 창 앞에 건너뛸 결정 수')
ap.add_argument('--noprof', action='store_true', help='eval: profiler 없이 처리량·VRAM 만, 마지막 창 뒤 바로 종료')
ap.add_argument('--plain', action='store_true', help='train: 창 없이 그대로 돌림(A4 숫자 비교·속도)')
ap.add_argument('--no_validate', action='store_true', help='torch.distributions 인자 검사 끔(C 후보 확인용)')
ap.add_argument('cmd', nargs=argparse.REMAINDER, help='-- <script.py> <args...>')
A = ap.parse_args()
cmd = A.cmd[1:] if A.cmd[:1] == ['--'] else A.cmd
script = os.path.abspath(cmd[0])
os.makedirs(A.out, exist_ok=True)
pydir = os.path.dirname(script)
pyroot = pydir if os.path.basename(script) == 'vessel_gym_train.py' else os.path.dirname(pydir)
for d in (pydir, pyroot):
    if d not in sys.path:
        sys.path.insert(0, d)
sys.argv = [script] + cmd[1:]

import torch
from torch.profiler import profile, ProfilerActivity, record_function

CUDA = torch.cuda.is_available()
now = time.perf_counter
if A.no_validate:   # Normal(...) 생성 때 인자 검사(.all() → bool → GPU 동기화)를 끔. 값 계산은 그대로
    torch.distributions.Distribution.set_default_validate_args(False)
ST = {'label': False, 'phase': False}
OUT = {'mode': A.mode, 'argv': sys.argv, 'torch': torch.__version__,
       'device': torch.cuda.get_device_name(0) if CUDA else 'cpu', 'plain': A.plain, 'no_validate': A.no_validate}


def sync():
    if CUDA:
        torch.cuda.synchronize()


def save():
    with open(os.path.join(A.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(OUT, f, indent=1, ensure_ascii=False)


def arg(name, default):
    a = sys.argv
    return int(a[a.index(name) + 1]) if name in a else default


def labeled(fn, name):
    @functools.wraps(fn)
    def w(*a, **k):
        if not ST['label']:
            return fn(*a, **k)
        with record_function(name):
            return fn(*a, **k)
    return w


# ── 구간 이름표: env 내부 · 정책 메서드 · 모듈 forward (W3·평가 창에서만 켜짐) ──
import config as cfg
import vessel_gym as vg
import networks as net
import vessel_gym_train as vgt
for n in ('_substep', '_radar', '_reward', '_build_obs', '_respawn'):
    if hasattr(vg.VesselBatchEnv, n):
        setattr(vg.VesselBatchEnv, n, labeled(getattr(vg.VesselBatchEnv, n), 'env.' + n))
net.CNNPolicy.evaluate_actions = labeled(net.CNNPolicy.evaluate_actions, 'policy.evaluate_actions')
vgt.comm_gather = labeled(vgt.comm_gather, 'comm_gather')   # eval_ckpt 은 import 때 이 이름을 가져감 → eval_ckpt import 전에 감쌈
MODS = {'MessageActor', 'ControlActor', 'Critic', 'GroundedAttention', 'RadarEncoder'}
_mstack = []


def _mpre(m, inp):
    if ST['label'] and type(m).__name__ in MODS:
        r = record_function('mod.' + type(m).__name__)
        r.__enter__()
        _mstack.append((m, r))


def _mpost(m, inp, out):
    if _mstack and _mstack[-1][0] is m:
        _mstack.pop()[1].__exit__(None, None, None)


from torch.nn.modules import module as _mm
if hasattr(_mm, 'register_module_forward_pre_hook'):
    _mm.register_module_forward_pre_hook(_mpre)
    _mm.register_module_forward_hook(_mpost)
else:
    OUT['note_modules'] = 'torch 에 전역 모듈 훅 없음 → mod.* 구간 없음'


# ── 호스트 동기화 호출 위치 세기(창 안에서만 설치): item·tolist·float·int·bool·cpu·numpy ──
SITES = {}
_SYNC_METHODS = ('item', 'tolist', '__float__', '__int__', '__bool__', 'cpu', 'numpy')
_orig_m = {m: getattr(torch.Tensor, m) for m in _SYNC_METHODS}
_TORCH_DIR = os.path.dirname(torch.__file__)


def _site():
    f = sys._getframe(2)
    while f is not None and (f.f_code.co_filename.startswith(_TORCH_DIR) or f.f_code.co_filename == __file__):
        f = f.f_back
    return f'{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}' if f else '?'


def _mk_sync(m):
    orig = _orig_m[m]

    def w(self, *a, **k):
        s = _site()
        SITES[(m, s)] = SITES.get((m, s), 0) + 1
        with record_function(f'sync|{m} @ {s}'):     # profiler 에서 이 호출 뒤 GPU 가 쉬는 시간을 잼
            return orig(self, *a, **k)
    return w


def sites_on():
    SITES.clear()
    for m in _SYNC_METHODS:
        setattr(torch.Tensor, m, _mk_sync(m))


def sites_off(tag, n):
    for m in _SYNC_METHODS:
        setattr(torch.Tensor, m, _orig_m[m])
    top = sorted(SITES.items(), key=lambda kv: -kv[1])[:25]
    OUT.setdefault(tag, {})['sync_sites_per_unit'] = {f'{m} @ {s}': c / n for (m, s), c in top}


def prof_start():
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if CUDA else [])
    try:
        p = profile(activities=acts)
        p.__enter__()
    except Exception as e:        # CUPTI 없음 등 → CPU 만
        OUT['note_profiler'] = f'CUDA 활동 못 켬({e!r}) → CPU 만'
        p = profile(activities=[ProfilerActivity.CPU])
        p.__enter__()
    return p


SYNC_OPS = ('aten::_local_scalar_dense', 'aten::item', 'cudaStreamSynchronize', 'cudaDeviceSynchronize',
            'cudaEventSynchronize', 'cudaMemcpyAsync', 'cudaMemcpy',
            'aten::nonzero', 'aten::masked_select', 'aten::_unique2', 'aten::repeat_interleave')   # 출력 크기 몰라 동기화하는 연산


def prof_finish(p, tag, wall_s, n):
    """profiler 를 닫고 창 하나의 표·요약을 남김. n = 창 안 단위 수(미니배치 또는 결정)."""
    p.__exit__(None, None, None)
    ka = p.key_averages()
    with open(os.path.join(A.out, f'prof_{tag}_cpu.txt'), 'w', encoding='utf-8') as f:
        f.write(ka.table(sort_by='self_cpu_time_total', row_limit=40))
    for key in ('self_device_time_total', 'self_cuda_time_total'):
        try:
            txt = ka.table(sort_by=key, row_limit=40)
            break
        except Exception:
            txt = None
    if txt:
        with open(os.path.join(A.out, f'prof_{tag}_gpu.txt'), 'w', encoding='utf-8') as f:
            f.write(txt)
    ev = p.events()
    gpu_iv, rng, cnt = [], {}, {k: 0 for k in SYNC_OPS}
    for e in ev:
        dt = getattr(e, 'device_type', None)
        if dt is not None and 'CUDA' in str(dt):
            gpu_iv.append((e.time_range.start, e.time_range.end))
            continue
        if e.name in cnt:
            cnt[e.name] += 1
        if e.name.startswith(('env.', 'mod.', 'policy.', 'comm_gather', 'clip', 'backward', 'Optimizer.step')):
            g = getattr(e, 'device_time_total', None)
            if g is None:
                g = getattr(e, 'cuda_time_total', 0)
            r = rng.setdefault(e.name, [0, 0.0, 0.0])
            r[0] += 1
            r[1] += e.time_range.elapsed_us() / 1e3
            r[2] += g / 1e3
    gpu_iv.sort()
    busy, cur = 0.0, None                     # 겹치는 커널은 합집합으로
    for s, t in gpu_iv:
        if cur is None or s > cur[1]:
            if cur:
                busy += cur[1] - cur[0]
            cur = [s, t]
        else:
            cur[1] = max(cur[1], t)
    if cur:
        busy += cur[1] - cur[0]
    # 동기화 호출별 비용: 막힌 시간(blocked) + 끝난 뒤 다음 GPU 작업 시작까지 GPU 가 논 시간(gpu_idle_after, 50 ms 상한)
    starts, sc = [s for s, _ in gpu_iv], {}
    for e in ev:
        if e.name.startswith('sync|'):
            t_end = e.time_range.end
            i = bisect.bisect_left(starts, t_end)
            gap = (starts[i] - t_end) / 1e3 if i < len(starts) else 0.0
            c = sc.setdefault(e.name[5:], [0, 0.0, 0.0])
            c[0] += 1
            c[1] += e.time_range.elapsed_us() / 1e3
            c[2] += min(gap, 50.0)
    OUT.setdefault(tag, {})['sync_cost_per_unit'] = {
        k: {'calls': v[0] / n, 'blocked_ms': v[1] / n, 'gpu_idle_after_ms': v[2] / n}
        for k, v in sorted(sc.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))}
    OUT.setdefault(tag, {}).update({
        'units': n, 'wall_ms_per_unit': 1e3 * wall_s / n,
        'gpu_busy_pct': 100.0 * (busy / 1e6) / wall_s if gpu_iv else None,
        'gpu_ms_per_unit': busy / 1e3 / n if gpu_iv else None,
        'host_sync_like_per_unit': {k: v / n for k, v in cnt.items() if v},
        'ranges_per_unit': {k: {'calls': v[0] / n, 'cpu_ms': v[1] / n, 'gpu_ms': v[2] / n}
                            for k, v in sorted(rng.items(), key=lambda kv: -kv[1][1])},
    })
    save()


# ── train: Adam.step · backward · clip 을 감싸 창 3개 ──
if A.mode == 'train':
    E, NV, T = arg('--envs', 1024), arg('--vessels', 16), arg('--rollout', 64)
    spu = cfg.N_EPOCH * math.ceil(E * NV * T / cfg.MINIBATCH_SIZE)    # update 당 grad step 수
    W = max(1, min(A.win, spu - 1))
    W1, W2, W3 = spu + 1, 2 * spu + 1, 3 * spu + 1                    # 각 update 의 첫 step 뒤에서 시작
    if A.plain:
        W1 = W2 = W3 = 10 ** 15                                         # 창 없음
    OUT.update(steps_per_update=spu, minibatch=cfg.MINIBATCH_SIZE, n_epoch=cfg.N_EPOCH, win=W,
               decisions_per_update=E * NV * T)
    C = {'n': 0, 'ph': [], 'tb0': None, 'tb1': None, 'tc0': None}

    _bw = torch.Tensor.backward

    def _backward(self, *a, **k):
        if ST['phase'] and C['tb0'] is None:
            sync(); C['tb0'] = now()
        if ST['label']:
            with record_function('backward'):
                r = _bw(self, *a, **k)
        else:
            r = _bw(self, *a, **k)
        if ST['phase']:
            sync(); C['tb1'] = now()
        return r
    torch.Tensor.backward = _backward

    _clip = torch.nn.utils.clip_grad_norm_

    def _clipw(*a, **k):
        if ST['phase'] and C['tc0'] is None:
            sync(); C['tc0'] = now()
        if ST['label']:
            with record_function('clip_grad_norm_'):
                return _clip(*a, **k)
        return _clip(*a, **k)
    torch.nn.utils.clip_grad_norm_ = _clipw

    _step = torch.optim.Adam.step

    def _stepw(self, *a, **k):
        if ST['phase']:
            sync(); ts0 = now()
        r = _step(self, *a, **k)
        C['n'] += 1
        n = C['n']
        if ST['phase']:
            sync(); ts1 = now()
            tc0 = C['tc0'] if C['tc0'] is not None else ts0
            C['ph'].append((C['tb0'] - C['tp'], C['tb1'] - C['tb0'], tc0 - C['tb1'], ts0 - tc0, ts1 - ts0))
            C['tp'] = ts1
            C['tb0'] = C['tb1'] = C['tc0'] = None
        if n == W1:
            sync(); C['t1'] = now()
        elif n == W1 + W:
            sync()
            OUT['W1_plain'] = {'ms_per_step': 1e3 * (now() - C['t1']) / W}
            save()
        elif n == W2:
            sync(); C['tp'] = now(); ST['phase'] = True
        elif n == W2 + W:
            ST['phase'] = False
            ph = C['ph']
            keys = ('forward_loss_zero_grad', 'backward', 'telemetry_blind_gradnorm', 'clip', 'optimizer')
            OUT['W2_phases_ms_per_step'] = {k: 1e3 * sum(x[i] for x in ph) / len(ph) for i, k in enumerate(keys)}
            OUT['W2_phases_ms_per_step']['sum'] = sum(OUT['W2_phases_ms_per_step'].values())
            save()
        elif n == W3:
            sync(); C['p'] = prof_start(); sites_on(); ST['label'] = True; C['t3'] = now()
        elif n == W3 + W:
            sync(); wall = now() - C['t3']; ST['label'] = False
            sites_off('W3_profile', W)
            prof_finish(C['p'], 'W3_profile', wall, W)
            if CUDA:
                OUT['peak_mem_alloc_MB'] = torch.cuda.max_memory_allocated() / 2**20
                OUT['peak_mem_reserved_MB'] = torch.cuda.max_memory_reserved() / 2**20
            save()
            print(f"[speed] W1 {OUT.get('W1_plain')} | W2 {OUT.get('W2_phases_ms_per_step')} | "
                  f"W3 {OUT['W3_profile']['wall_ms_per_unit']:.1f} ms/step gpu_busy={OUT['W3_profile']['gpu_busy_pct']}",
                  flush=True)
        return r
    torch.optim.Adam.step = _stepw
    t0 = now()
    vgt.main()
    OUT['total_wall_s'] = now() - t0
    save()

# ── eval: env.step 호출 수로 burn-in 창·평가 창 ──
else:
    BURN = arg('--burnin', 1200)
    WINS = [('eval_window', (BURN + A.skip, BURN + A.skip + A.win))]
    if BURN >= A.skip + A.win:                       # burn-in 이 창 하나를 담을 만큼 길 때만
        WINS.insert(0, ('burnin_window', (A.skip, A.skip + A.win)))
    C = {'n': 0}
    _envstep = vg.VesselBatchEnv.step

    def _stepw(self, *a, **k):
        n = C['n']
        for tag, (s, e) in WINS:
            if n == s:
                sync()
                if CUDA:
                    torch.cuda.reset_peak_memory_stats()
                C[tag] = (now(), None if A.noprof else prof_start())
                if not A.noprof:
                    sites_on()
                ST['label'] = not A.noprof
            elif n == e:
                sync(); wall = now() - C[tag][0]; ST['label'] = False
                dps = A.win * self.E * self.N / wall
                if C[tag][1] is not None:
                    sites_off(tag, A.win)
                    prof_finish(C[tag][1], tag, wall, A.win)
                OUT.setdefault(tag, {})
                OUT[tag].update(dec_per_s=dps, E=int(self.E), N=int(self.N), win=A.win)
                if CUDA:
                    OUT[tag]['peak_mem_alloc_MB'] = torch.cuda.max_memory_allocated() / 2**20
                    OUT[tag]['peak_mem_reserved_MB'] = torch.cuda.max_memory_reserved() / 2**20
                save()
                print(f"[speed] {tag} E={self.E} {dps:.0f} dec/s", flush=True)
                if A.noprof and tag == 'eval_window':
                    sys.stdout.flush()
                    os._exit(0)
        C['n'] = n + 1
        if ST['label']:
            with record_function('env.step'):
                return _envstep(self, *a, **k)
        return _envstep(self, *a, **k)
    vg.VesselBatchEnv.step = _stepw
    t0 = now()
    importlib.import_module('eval_ckpt').main()
    OUT['total_wall_s'] = now() - t0
    save()
