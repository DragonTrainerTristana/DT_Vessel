#!/usr/bin/env python
"""speed_profile.py — 학습·평가 속도 측정 래퍼 (측정 전용, 2026-12-18).

학습·평가 파일은 안 고침. 이 프로세스 안에서만 함수를 감싸 시간을 잼(가중치·난수·출력 숫자 불변):
  --mode train : vessel_gym_train.main() 을 그대로 돌리며 Adam.step 횟수로 update 2·3·4 안에 창 3개
      W1 순수      창 앞뒤만 동기화              → 미니배치 1개(grad step 1번) ms
      W2 단계별    경계마다 동기화               → forward+loss / backward / 계측(blind·grad norm) / clip / optimizer ms
      W3 profiler  torch.profiler(CPU+CUDA)      → 구간별 CPU·GPU ms, 호스트 동기화 횟수, GPU 바쁨 비율
  --mode eval  : 평가 스크립트(eval_ckpt.py 또는 eval_scripted.py)를 이 프로세스에서 그대로 돌리며 env.step 호출 수로 평가 구간에 창 3개
      plain [burnin+skip, +win)        계측 없음 → step ms · dec/s · 창 시각(nvidia-smi 기록과 맞춤)
      sync  [+win, +2win)              호스트 동기화 호출 위치별 횟수 · 그 호출에서 CPU 가 막힌 시간(동기화 말고는 계측 없음)
      sect  [+2win, +3win)              구간 경계마다 cuda 동기화 → env(하위 _substep·_radar·_reward·_build_obs·_respawn)·정책(comm_gather·ctr_actor)·
                                       Woerner(observe·after_step)·나머지(지표 기록 등) ms, 호스트 동기화 호출 위치
      ops   [+3win, +3win+ops_win)     TorchDispatchMode 로 aten 연산 수(뷰 제외, 출력이 GPU 텐서) = 커널 실행 수 근사, 구간별 · 구간별 가장 큰
                                       출력 텐서(모양·MB) · 레이더 도달 거리(범위 + 선체 반대각 + 1 m) 안 타선 쌍 비율
      --noprof 면 plain 만, --exit 면 마지막 창 뒤 바로 종료(탐침). torch.profiler 는 이 Windows 기계에서 커널 시간을 못 받아(옛 CUDA 이벤트 방식) 평가에선 안 씀
결과: <out>/summary.json · prof_<창>_cpu.txt · prof_<창>_gpu.txt
"""
import argparse, bisect, functools, importlib, json, math, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['train', 'eval'], required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--win', type=int, default=128, help='train: 창당 미니배치 수 / eval: 창당 결정 수')
ap.add_argument('--skip', type=int, default=50, help='eval: 각 창 앞에 건너뛸 결정 수')
ap.add_argument('--noprof', action='store_true', help='eval: plain 창만 · train: W3(profiler) 창 없음')
ap.add_argument('--ops_win', type=int, default=3, help='eval: ops 창 결정 수')
ap.add_argument('--exit', action='store_true', help='eval: 마지막 창 뒤 바로 종료(탐침)')
ap.add_argument('--plain', action='store_true', help='train: 창 없이 그대로 돌림(A4 숫자 비교·속도)')
ap.add_argument('--no_validate', action='store_true', help='torch.distributions 인자 검사 끔(C 후보 확인용)')
ap.add_argument('cmd', nargs=argparse.REMAINDER, help='-- <script.py> <args...>')
A = ap.parse_args()
cmd = A.cmd[1:] if A.cmd[:1] == ['--'] else A.cmd
script = os.path.abspath(cmd[0])
os.makedirs(A.out, exist_ok=True)
pydir = os.path.dirname(script)
pyroot = pydir if os.path.basename(script) == 'vessel_gym_train.py' else os.path.dirname(pydir)
for d in (os.path.join(os.getcwd(), 'eval'), os.getcwd(), pydir, pyroot):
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


SEC = {'on': False, 'ops': False, 'acc': {}, 'cnt': {}, 'stack': []}    # eval sect·ops 창: 구간 동기화 시간 · 연산 수 귀속용 이름 스택


def labeled(fn, name):
    """train W3 = profiler 이름표 · eval sect 창 = 앞뒤 cuda 동기화로 구간 시간 · eval ops 창 = 연산 귀속 이름"""
    @functools.wraps(fn)
    def w(*a, **k):
        if not (ST['label'] or SEC['on'] or SEC['ops']):
            return fn(*a, **k)
        SEC['stack'].append(name)
        if SEC['on']:
            sync(); t = now()
        try:
            if ST['label']:
                with record_function(name):
                    return fn(*a, **k)
            return fn(*a, **k)
        finally:
            if SEC['on']:
                sync(); SEC['acc'][name] = SEC['acc'].get(name, 0.0) + now() - t
                SEC['cnt'][name] = SEC['cnt'].get(name, 0) + 1
            SEC['stack'].pop()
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
if A.mode == 'eval':
    net.ControlActor.forward = labeled(net.ControlActor.forward, 'ctr_actor')
    if os.path.basename(script) == 'eval_scripted.py':      # 주 평가: Woerner 조우 추적(eval_scripted 의 env.step 감싸개 안)
        import colregs_woerner as _cw
        _cw_build = _cw.build                                 # 클래스를 build(vg) 안에서 만듦 → 만든 뒤 메서드를 감쌈

        def _build(*a, **k):
            cls = _cw_build(*a, **k)
            for _m in ('observe', 'after_step'):
                setattr(cls, _m, labeled(getattr(cls, _m), 'woerner.' + _m))
            return cls
        _cw.build = _build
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
        t = now()
        try:
            if ST['label']:
                with record_function(f'sync|{m} @ {s}'):     # profiler 에서 이 호출 뒤 GPU 가 쉬는 시간을 잼
                    return orig(self, *a, **k)
            return orig(self, *a, **k)
        finally:                                          # 호출 수 · 그 호출 안에서 CPU 가 막힌 시간(= GPU 가 앞 작업을 끝낼 때까지)
            r = SITES.setdefault((m, s), [0, 0.0])
            r[0] += 1
            r[1] += now() - t
    return w


def sites_on():
    SITES.clear()
    for m in _SYNC_METHODS:
        setattr(torch.Tensor, m, _mk_sync(m))


def sites_off(tag, n):
    for m in _SYNC_METHODS:
        setattr(torch.Tensor, m, _orig_m[m])
    top = sorted(SITES.items(), key=lambda kv: -kv[1][0])[:25]
    OUT.setdefault(tag, {})['sync_sites_per_unit'] = {f'{m} @ {s}': c / n for (m, s), (c, _) in top}
    OUT[tag]['sync_blocked_ms_per_unit'] = {f'{m} @ {s}': 1e3 * b / n for (m, s), (_, b) in top}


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
    kd = [t - s0 for s0, t in gpu_iv]                # 커널 길이 µs
    launches = sum(1 for e in ev if e.name in ('cudaLaunchKernel', 'cuLaunchKernel', 'cudaLaunchKernelExC'))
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
        'kernels_per_unit': len(kd) / n, 'launches_per_unit': launches / n,
        'kernel_us_mean': sum(kd) / len(kd) if kd else None,
        'kernels_lt10us_per_unit': sum(1 for d in kd if d < 10) / n,
        'kernels_lt10us_ms_per_unit': sum(d for d in kd if d < 10) / 1e3 / n,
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
    elif A.noprof:
        W3 = 10 ** 15                                                   # profiler 창 없음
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
            if CUDA:
                OUT['peak_mem_alloc_MB'] = torch.cuda.max_memory_allocated() / 2**20
                OUT['peak_mem_reserved_MB'] = torch.cuda.max_memory_reserved() / 2**20
            save()
            if A.noprof:
                print(f"[speed] W1 {OUT.get('W1_plain')} | W2 {OUT['W2_phases_ms_per_step']} | peak {OUT.get('peak_mem_reserved_MB')} MB", flush=True)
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
    import datetime
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    BURN = arg('--burnin', 1200)
    s0 = BURN + A.skip
    WINS = [('eval_plain', s0, s0 + A.win)]
    if not A.noprof:
        WINS += [('eval_sync', s0 + A.win, s0 + 2 * A.win), ('eval_sect', s0 + 2 * A.win, s0 + 3 * A.win),
                 ('eval_ops', s0 + 3 * A.win, s0 + 3 * A.win + A.ops_win)]
    OPS, BIG, REACH = {}, {}, []

    class _OpCount(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if not getattr(func, 'is_view', False):
                k, hit = (SEC['stack'][-1] if SEC['stack'] else 'rest'), False
                for t in tree_flatten(out)[0]:
                    if isinstance(t, torch.Tensor) and (t.is_cuda or not CUDA):
                        hit = True
                        nb = t.numel() * t.element_size()
                        if nb > BIG.get(k, (0,))[0]:
                            BIG[k] = (nb, list(t.shape), str(t.dtype).replace('torch.', ''), str(func))
                if hit:
                    OPS[k] = OPS.get(k, 0) + 1
            return out

    def _reach(env):    # 레이더가 맞을 수 있는 타선 쌍 비율 — 이보다 먼 타선은 어떤 ray 의 t 도 RADAR_RANGE 이상(best 초기값)이라 결과에 영향 없음
        SEC['stack'].append('probe')                # 이 측정 자체의 연산은 'probe' 로 따로 셈(합계에서 뺌)
        with torch.no_grad():
            r = float(vg.RADAR_RANGE) + math.hypot(vg.SHIP_HALF_LEN, vg.SHIP_HALF_BEAM) + 1.0
            d = torch.cdist(env.pos.float(), env.pos.float())
            off = ~torch.eye(env.N, dtype=torch.bool, device=d.device)
            REACH.append(((d < r) & off).sum().item() / (env.E * env.N * (env.N - 1)))
        SEC['stack'].pop()
    C = {'n': 0}
    _envstep = labeled(vg.VesselBatchEnv.step, 'env')
    TOP = ('env', 'comm_gather', 'ctr_actor', 'woerner.observe', 'woerner.after_step')

    def _start(tag):
        sync()
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        C[tag] = (now(), datetime.datetime.now().strftime('%Y/%m/%d %H:%M:%S.%f')[:-3])
        if tag == 'eval_sync':
            sites_on()
        elif tag == 'eval_sect':
            SEC['acc'].clear(); SEC['cnt'].clear(); SEC['on'] = True
        elif tag == 'eval_ops':
            OPS.clear(); BIG.clear(); REACH.clear(); SEC['ops'] = True; C['mode'] = _OpCount(); C['mode'].__enter__()

    def _stop(tag, env, w):
        sync(); wall = now() - C[tag][0]
        o = OUT.setdefault(tag, {})
        if tag == 'eval_sync':
            sites_off(tag, w)
        elif tag == 'eval_sect':
            SEC['on'] = False
            sec = {k: 1e3 * v / w for k, v in sorted(SEC['acc'].items(), key=lambda kv: -kv[1])}
            o['sections_ms'] = sec
            o['section_calls_per_step'] = {k: v / w for k, v in SEC['cnt'].items()}
            o['rest_ms'] = 1e3 * wall / w - sum(sec.get(k, 0.0) for k in TOP)
        elif tag == 'eval_ops':
            C['mode'].__exit__(None, None, None); SEC['ops'] = False
            OPS.pop('probe', None); BIG.pop('probe', None)
            o['ops_per_step'] = {k: v / w for k, v in sorted(OPS.items(), key=lambda kv: -kv[1])}
            o['ops_total_per_step'] = sum(OPS.values()) / w
            o['largest_output'] = {k: {'MB': v[0] / 2**20, 'shape': v[1], 'dtype': v[2], 'op': v[3]} for k, v in BIG.items()}
            o['radar_reach_pair_frac'] = sum(REACH) / len(REACH) if REACH else None
            cb = getattr(vg.VesselBatchEnv, '_RADAR_CHUNK_BYTES', None)
            if cb:
                jc = max(1, cb // (env.E * env.N * vg.RADAR_RAYS * 4))
                o['radar'] = {'chunk_bytes': cb, 'Jc': jc, 'ship_loop_iters': math.ceil(env.N / jc),
                              'obstacles_K': int(env.obstacles.shape[0]), 'rays': vg.RADAR_RAYS, 'range_m': float(vg.RADAR_RANGE),
                              'targets_per_ray': f'타선 {env.N - 1} + 장애물 {int(env.obstacles.shape[0])} + 벽 4'}
        o.update(step_ms=1e3 * wall / w, dec_per_s=w * env.E * env.N / wall, E=int(env.E), N=int(env.N), win=w,
                 t_start=C[tag][1], t_end=datetime.datetime.now().strftime('%Y/%m/%d %H:%M:%S.%f')[:-3])
        if CUDA:
            o['peak_mem_reserved_MB'] = torch.cuda.max_memory_reserved() / 2**20
        save()
        print(f"[speed] {tag} E={env.E} {o['step_ms']:.1f} ms/step {o['dec_per_s']:.0f} dec/s", flush=True)

    def _stepw(self, *a, **k):
        n = C['n']
        for tag, s1, e1 in WINS:
            if n == e1:
                _stop(tag, self, e1 - s1)
                if A.exit and tag == WINS[-1][0]:
                    sys.stdout.flush()
                    os._exit(0)
            if n == s1:
                _start(tag)
        C['n'] = n + 1
        if SEC['ops']:
            _reach(self)
        return _envstep(self, *a, **k)
    vg.VesselBatchEnv.step = _stepw
    t0 = now()
    if os.path.basename(script) == 'eval_ckpt.py':
        importlib.import_module('eval_ckpt').main()
    else:                                           # eval_scripted.py 등: 같은 프로세스에서 __main__ 으로
        import runpy
        runpy.run_path(script, run_name='__main__')
    OUT['total_wall_s'] = now() - t0
    save()
