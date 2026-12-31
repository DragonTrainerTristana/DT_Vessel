#!/usr/bin/env python
"""fast_check.py (2026-12-31) — '결과는 똑같고 더 빠른가' 확인. 저장소 코드는 안 고침: 이 프로세스 안에서만 함수를 바꿔 끼움.

time <제한 초> <스크립트> <인자...>            대충 시간만: 한 번 띄워 '지금' ↔ '바꾼 뒤'를 번갈아 재고 바로 끝냄. 저장 없음
      바꾼 뒤 = 옛 무전기 끔 + 레이더 거르기 + 분포 인자 검사 끔 (텔레메트리 GPU 누적은 도는 중에 못 바꿔서 뺌)
run <변형> <제한 초> <스크립트> <인자...>      클론의 Python 폴더에서 실행
  base  그대로
  msg   옛 무전기(MessageActor) 계산 끔 + 그 입력 사본(px) 저장 안 함. 그 출력에 0 을 곱하는 설정에서만 돎(아니면 멈춤)
  all   msg + 먼 배 레이더 미리 거르기(radar_pf.py) + 텔레메트리 GPU 누적 + 분포 인자 검사 끔
report <로그 폴더> <모델 폴더> <trunk.pt>       표와 판정. 기준은 아래 상수·judge_* 에 결과 보기 전에 고정
"""
import filecmp
import os
import re
import sys
import time

ADAM_REL_MAX = 1e-5     # 가중치가 전부 같을 때만 허용하는 Adam 기록의 상대 차이. 12-18 GPU 재실행 차이 = 8.6e-07
ARMS = {'off': '통신 없는 배', 'comm': '통신 배'}
WHAT = {'base2': '아무것도 안 바꾸고 다시', 'msg': '옛 무전기 끔', 'all': '옛 무전기 끔 + 레이더 거르기 + 기록 방식'}


SEED_HOURS = {'train': 3.5, 'eval': 6.1}     # 12-18 기록: 시드 1개 학습 3.5 h · 시드 43 평가+곡선 6.80 h 에서 중복 점 41.5분 뺌(12-31 고침, 전 값 6.8)


def _begin(limit, script):
    """시간 제한을 걸고 클론 코드를 import 할 수 있게 함 → 학습 스크립트인가."""
    import threading

    def _over():
        print(f'[check] {limit}초 넘음 - 이 실행만 끝냄', flush=True)
        os._exit(9)
    tm = threading.Timer(limit, _over)
    tm.daemon = True
    tm.start()
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'eval')]
    return os.path.basename(script) == 'vessel_gym_train.py'


def _start(script, args, train):
    sys.argv = [script] + args
    if train:
        import vessel_gym_train as vgt
        vgt.main()
    else:
        import runpy
        runpy.run_path(script, run_name='__main__')


def _zero_msg(networks):
    def forward(self, x, goal, self_state, situation=None):
        if networks.COMM_LATENT != 0.0:
            raise SystemExit('[check] 중단: 옛 무전기 출력이 쓰이는 설정(COMM_LATENT != 0)')
        return x.new_zeros(x.shape[0], x.shape[1], self.msg_dim)
    return forward


class Meter:
    """tick() 을 skip 번 부른 뒤부터 block 번씩 지금(0) ↔ 바꾼 뒤(1)를 번갈아 잼. 첫 쌍은 몸풀기라 버림."""

    def __init__(self, mode, sync, skip, block, pairs):
        self.mode, self.sync, self.skip, self.block, self.pairs = mode, sync, skip, block, pairs
        self.n, self.t, self.sec = 0, 0.0, [0.0, 0.0]

    def tick(self):
        self.n += 1
        k, r = divmod(self.n - self.skip, self.block)
        if r or not 0 <= k <= 2 * self.pairs:
            return False
        self.sync()
        if k > 2:
            self.sec[(k - 1) % 2] += time.perf_counter() - self.t
        self.mode(k % 2)
        self.t = time.perf_counter()
        return k == 2 * self.pairs

    def ms(self):
        return [1e3 * s / (self.block * (self.pairs - 1)) for s in self.sec]


def quick(limit, script, args):
    train = _begin(limit, script)
    import torch
    import config as cfg
    import networks
    import radar_pf
    import vessel_gym as vg
    if train and cfg.AUX_LOSS_SCALE != 0.0:
        raise SystemExit('[check] 중단: 보조손실이 켜져 있어 옛 무전기가 학습에 쓰임')
    now = (networks.MessageActor.forward, vg.VesselBatchEnv._radar)
    radar_pf.install(vg)
    new = (_zero_msg(networks), vg.VesselBatchEnv._radar)

    def mode(fast):
        networks.MessageActor.forward, vg.VesselBatchEnv._radar = new if fast else now
        torch.distributions.Distribution.set_default_validate_args(not fast)
    mode(1)                                     # 재기 전 구간(워밍업)은 빠른 쪽으로 지나감
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def arg(k):
        return int(args[args.index(k) + 1])

    def end(kind, what, a, b, unit):
        h = SEED_HOURS[kind]
        print(f'\n=> {what}: {a:.1f}{unit} → {b:.1f}{unit} ({a / b:.1f}배 빠름)\n[time] {kind} {h} {h * b / a:.2f}', flush=True)
        os._exit(0)

    if train:                                   # 항해 32걸음 = 5걸음씩, 학습 계산 = 8번씩 번갈아
        E, N, T = arg('--envs'), arg('--vessels'), arg('--rollout')
        steps = Meter(mode, sync, arg('--resume_warmup') + 2, 5, 3)
        grads = Meter(mode, sync, 2, 8, 4)
        _opt = torch.optim.Adam.step

        def opt_step(self, *a, **k):
            out = _opt(self, *a, **k)
            if grads.tick():
                n_grad = cfg.N_EPOCH * -(-E * N * T // cfg.MINIBATCH_SIZE)
                r, u = steps.ms(), grads.ms()
                print(f'[check] 항해 한 걸음 {r[0]:.1f} → {r[1]:.1f} ms · 학습 계산 한 번 {u[0]:.1f} → {u[1]:.1f} ms × {n_grad}', flush=True)
                end('train', f'학습 {E * N * T:,} 결정', *((T * r[i] + n_grad * u[i]) / 1e3 for i in (0, 1)), '초')
            return out
        torch.optim.Adam.step = opt_step
    else:
        steps = Meter(mode, sync, arg('--burnin') + 5, 15, 3)
    _step = vg.VesselBatchEnv.step

    def step(self, *a, **k):
        if steps.tick():
            mode(1)
            if not train:
                end('eval', '평가 한 걸음', *steps.ms(), ' ms')
        return _step(self, *a, **k)
    vg.VesselBatchEnv.step = step
    _start(script, args, train)
    raise SystemExit('[check] 다 재기 전에 끝남')


def run(variant, limit, script, args):
    train = _begin(limit, script)
    if variant == 'all':
        os.environ.update(VESSEL_GRAD_TELEMETRY_DEFER='1', VESSEL_VALIDATE_ARGS='0')
    import torch
    import config as cfg
    import networks
    import vessel_gym as vg
    import vessel_gym_train as vgt

    if variant != 'base':
        if train and cfg.AUX_LOSS_SCALE != 0.0:
            raise SystemExit('[check] 중단: 보조손실이 켜져 있어 옛 무전기가 학습에 쓰임')
        networks.MessageActor.forward = _zero_msg(networks)
        if train:                       # px(파트너 레이더 사본)는 MessageActor 만 읽음 → 폭 1 로 줄여 저장(모양 규칙만 유지)
            _gather = vgt.comm_gather

            def _gather_small(*a, **k):
                om, p, *rest = _gather(*a, **k)
                return (om, (p[0][..., :1].clone(),) + tuple(p[1:]), *rest)
            vgt.comm_gather = _gather_small
    if variant == 'all':
        import radar_pf
        radar_pf.install(vg)
        torch.distributions.Distribution.set_default_validate_args(False)     # 평가 스크립트는 VALIDATE_ARGS 를 안 읽음

    seen = {'n': 0}
    _step = vg.VesselBatchEnv.step

    def step(self, *a, **k):
        seen['n'] += 1
        seen['t1'] = time.perf_counter()
        if seen['n'] == 51:
            seen['t0'] = seen['t1']
        return _step(self, *a, **k)
    vg.VesselBatchEnv.step = step

    t0 = time.perf_counter()
    _start(script, args, train)
    ms = 1e3 * (seen['t1'] - seen['t0']) / (seen['n'] - 51) if seen['n'] > 51 else float('nan')
    gb = [f() / 2**30 for f in (torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)] if torch.cuda.is_available() else [0.0, 0.0]
    print(f'\n[check] variant={variant} wall={time.perf_counter() - t0:.1f}s step_ms={ms:.2f} '
          f'alloc_GB={gb[0]:.2f} reserved_GB={gb[1]:.2f}', flush=True)


# ── 비교 ──
def _eq(x, y):
    import torch
    return torch.equal(x, y) if torch.is_tensor(x) and torch.is_tensor(y) else x == y


def judge_train(mdl, logs, arm, var):
    """base 와 var 의 5 update 뒤 결과 비교 → (같은가, 설명)."""
    import torch
    pa, pb = (os.path.join(mdl, f'{arm}_{v}') for v in ('base', var))
    if not (os.path.exists(pa + '.pt') and os.path.exists(pb + '.pt')):
        return None, '실행 실패(로그 확인)'
    a, b = (torch.load(p + '.pt', map_location='cpu', weights_only=False) for p in (pa, pb))   # 이 확인이 만든 파일만 엶
    wa, wb = a['model_state_dict'], b['model_state_dict']
    bad_w = [k for k in wa if k not in wb or not _eq(wa[k], wb[k])] + [k for k in wb if k not in wa]
    bad_o = [k for k in ('value_norm', 'steps') if a[k] != b[k]]
    bad_c = [s for s in ('.csv', '_aux.csv', '_ep.csv') if not filecmp.cmp(pa + s, pb + s, shallow=False)]
    lines = [[ln for ln in open(os.path.join(logs, f'train_{arm}_{v}.log'), encoding='utf-8', errors='replace')
              if ln.startswith(('[grad]', '[ppo]'))] for v in ('base', var)]
    if lines[0] != lines[1] or not lines[0]:
        bad_c.append('로그의 [grad]·[ppo] 줄')
    sa, sb = a['optimizer_state_dict']['state'], b['optimizer_state_dict']['state']
    dead, rel, n_el, miss = 0, 0.0, 0, 0
    for i in sorted(set(sa) | set(sb)):
        ea, eb = sa.get(i), sb.get(i)
        if all(e is None or not (e['exp_avg'].any() or e['exp_avg_sq'].any()) for e in (ea, eb)):
            dead += 1                   # 기울기가 늘 0 이던 칸(옛 무전기) — 가중치에 영향 없음
            continue
        if ea is None or eb is None or not _eq(ea['step'], eb['step']):
            miss += 1
            continue
        for k in ('exp_avg', 'exp_avg_sq'):
            d = (ea[k].double() - eb[k].double()).abs()
            n_el += int((d > 0).sum())
            rel = max(rel, float((d / ea[k].double().abs().clamp_min(1e-30)).max()))
    ok = not (bad_w or bad_o or bad_c or miss) and rel <= ADAM_REL_MAX
    msg = f'가중치 {len(wa)}개 중 다른 것 {len(bad_w)}개'
    if bad_o or bad_c:
        msg += ' · 다른 것: ' + ', '.join(bad_o + bad_c)
    if miss:
        msg += f' · Adam 칸 {miss}개 안 맞음'
    if n_el:
        msg += f' · Adam 기록 원소 {n_el}개가 끝자리만 다름(상대 {rel:.1e})'
    return ok, msg + f' · 늘 0 인 칸 {dead}개 제외'


def _text(path):
    return [ln for ln in open(path, encoding='utf-8', errors='replace')
            if ln.strip() and not re.search(r'dec/s|ETA|경과|^\[check\]|Warning|torch\.zeros\(\*s', ln)]


def judge_eval(logs, arm, var):
    pa, pb = (os.path.join(logs, f'eval_{arm}_{v}.log') for v in ('base', var))
    ta, tb = _text(pa), _text(pb)
    if not any('woerner-COLREGs' in ln for ln in ta) or not any('woerner-COLREGs' in ln for ln in tb):
        return None, '실행 실패(로그 확인)'
    n = sum(x != y for x, y in zip(ta, tb)) + abs(len(ta) - len(tb))
    return n == 0, f'출력 {len(ta)}줄 중 다른 줄 {n}개'


def _num(path, pat):
    m = re.findall(pat, open(path, encoding='utf-8', errors='replace').read()) if os.path.exists(path) else []
    return tuple(float(x) for x in (m[-1] if isinstance(m[-1], tuple) else (m[-1],))) if m else None


def report(logs, mdl, trunk):
    import torch
    say = {True: '같음', False: '★다름', None: '★못 잼'}
    out, allok = [], []
    out += ['# 2026-12-31 빠른 계산 확인 결과', '', open(os.path.join(logs, 'env.txt'), encoding='utf-8').read().strip(), '',
            '## 학습(5 update = 327,680 결정, 9.04M trunk 에서 이어서)', '',
            '| 배 | 바꾼 것 | 결과 | 학습 계산 s | 항해 s | 합 s | 빨라짐 | 최고 VRAM GB | 자세히 |', '|---|---|---|---|---|---|---|---|---|']
    for arm, name in ARMS.items():
        t, g = {}, {}
        for v in ('base', 'base2', 'msg', 'all'):
            L = os.path.join(logs, f'train_{arm}_{v}.log')
            t[v] = _num(L, r'roll=([0-9.]+)s upd=([0-9.]+)s')
            g[v] = _num(L, r'reserved_GB=([0-9.]+)')
        ref = [sum(t[v]) for v in ('base', 'base2') if t[v]]
        ref = sum(ref) / len(ref) if ref else None
        ctl = judge_train(mdl, logs, arm, 'base2')
        for v in ('base', 'base2', 'msg', 'all'):
            ok, why = (True, '기준') if v == 'base' else ctl if v == 'base2' else judge_train(mdl, logs, arm, v)
            if ok is False and v != 'base2' and ctl[0] is not True:
                ok, why = None, '안 바꾼 것끼리도 달라 판정 못 함 · ' + why
            if v in ('msg', 'all'):
                allok.append(ok)
            r, u = t[v] or (float('nan'),) * 2
            out.append(f"| {name} | {WHAT.get(v, '그대로')} | {'기준' if v == 'base' else say[ok]} | {u:.1f} | {r:.1f} | {r + u:.1f} | "
                       f"{(f'{ref / (r + u):.2f}배' if ref and r + u > 0 else '-')} | {(g[v] or (float('nan'),))[0]:.1f} | {why} |")
    if os.path.exists(trunk) and os.path.exists(os.path.join(mdl, 'comm_base.pt')):   # 확인이 상황별 신경망 5개를 다 지나갔나
        w0 = torch.load(trunk, map_location='cpu', weights_only=False)['model_state_dict']
        for arm, name in ARMS.items():
            w1 = torch.load(os.path.join(mdl, f'{arm}_base.pt'), map_location='cpu', weights_only=False)['model_state_dict']
            n = sum(any(not _eq(w0[k], w1[k]) for k in w0 if k.startswith(f'ctr_actor.experts.{e}.') and 'radar_encoder' not in k)
                    for e in range(5))
            out.append(f'- {name}: 상황별 신경망 5개 중 {n}개가 이 구간에서 실제로 학습됨')
    out += ['', '## 평가(주 평가 명령, 짧게)', '', '| 배 | 결과 | 한 걸음 ms(그대로 → 전부) | 빨라짐 | 자세히 |', '|---|---|---|---|---|']
    for arm, name in ARMS.items():
        ok, why = judge_eval(logs, arm, 'all')
        allok.append(ok)
        s0, s1 = (_num(os.path.join(logs, f'eval_{arm}_{v}.log'), r'step_ms=([0-9.]+)') for v in ('base', 'all'))
        sp = f'{s0[0]:.1f} → {s1[0]:.1f} | {s0[0] / s1[0]:.2f}배' if s0 and s1 else '- | -'
        out.append(f'| {name} | {say[ok]} | {sp} | {why} |')
    verdict = '통과 - 전부 결과가 같음' if all(o is True for o in allok) else '불통과 - 위 표의 ★ 줄 확인'
    out += ['', f'**판정: {verdict}**', '',
            f'- 같음 = 가중치·ValueNorm·학습 CSV 3개·[grad]·[ppo] 줄이 전부 같음(Adam 기록만 상대 {ADAM_REL_MAX:g} 이하 차이 허용). 평가는 출력 글자가 같음(시간 줄 제외)',
            '- 시드 43 하나, 5 update 만 봄. 학습 전체(몇 시간)를 끝까지 같은지 잰 것은 아님']
    print('\n'.join(out))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:])
    elif sys.argv[1] == 'time':
        quick(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else:
        report(*sys.argv[2:5])
