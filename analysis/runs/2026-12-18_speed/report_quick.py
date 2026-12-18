#!/usr/bin/env python
"""report_quick.py <out_quick> — _run_quick.sh 결과 정리(표준 라이브러리만, 2026-12-18).

Q1 비트 비교 원문 · Q2 평가 step 분해(E·스크립트별) + 구간별 step = a + b·E 맞춤(env 당 몫) + 레이더 상세 + 동기화·GPU 빈 시간 ·
Q3 파일럿 준비 표. GPU 빈 시간 = (1 − nvidia-smi 사용률) × step = 동기화·CPU 실행 빈틈을 다 없애도 줄일 수 있는 최대치(커널 그대로).
커널 길이는 이 기계에서 못 잼(torch.profiler 가 CUPTI 커널 기록을 못 받음).
"""
import datetime as dt
import json, os, re, sys

O = sys.argv[1]
P = print
TF = '%Y/%m/%d %H:%M:%S.%f'
ES = (64, 256, 1024, 4096)
METRIC_FILES = ('eval_ckpt.py', 'eval_scripted.py', 'colregs_woerner.py')


def js(p):
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def gpu_rows():
    rows = []
    try:
        with open(os.path.join(O, 'gpu.csv'), encoding='utf-8', errors='replace') as f:
            for ln in f:
                x = [v.strip() for v in ln.split(',')]
                try:
                    rows.append((dt.datetime.strptime(x[0], TF), float(x[1])))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return rows


G = gpu_rows()


def util(w):
    try:
        a, b = dt.datetime.strptime(w['t_start'], TF), dt.datetime.strptime(w['t_end'], TF)
    except Exception:
        return None, 0
    u = [r[1] for r in G if a <= r[0] <= b]
    return (sum(u) / len(u) if u else None), len(u)


def f(x, d=1):
    return '—' if x is None else f'{x:.{d}f}'


def fit(pts):
    """최소제곱 y = a + b·E → (a, b) · 점 2개 미만이면 None."""
    if len(pts) < 2:
        return None
    n = len(pts); mx = sum(e for e, _ in pts) / n; my = sum(y for _, y in pts) / n
    sxx = sum((e - mx) ** 2 for e, _ in pts)
    b = sum((e - mx) * (y - my) for e, y in pts) / sxx
    return my - b * mx, b


def groups(se):
    """sect 창 구간 → 보고 묶음 ms/step."""
    sec = se.get('sections_ms', {})
    env = sec.get('env', 0.0)
    rad, dyn = sec.get('env._radar', 0.0), sec.get('env._substep', 0.0)
    return {'레이더': rad, '동역학': dyn, 'env 기타(보상·obs·재스폰·판정)': env - rad - dyn,
            '정책(comm_gather·ctr_actor)': sec.get('comm_gather', 0.0) + sec.get('ctr_actor', 0.0),
            'Woerner': sec.get('woerner.observe', 0.0) + sec.get('woerner.after_step', 0.0),
            '지표 기록·나머지': se.get('rest_ms', 0.0)}


def why_missing(kind, E):
    log = os.path.join(O, f'Q2_{kind}_E{E}.log')
    if not os.path.exists(log):
        return '안 돎'
    t = open(log, encoding='utf-8', errors='replace').read()
    return '메모리 부족' if 'out of memory' in t.lower() else ((t.strip().splitlines() or [''])[-1][:70] or '결과 없음')


P('# 빠른 측정 결과 (_run_quick.sh)\n')
try:
    P('```\n' + open(os.path.join(O, 'env.txt'), encoding='utf-8').read().strip() + '\n```\n')
except FileNotFoundError:
    pass

P('## Q1 A4 비트 차이 원인 나누기 (5 update, A4 기본 a4_base.pt 와 비교)\n')
P('- base3 = 기본 다시 · val0 = 인자 검사만 끔 · tel0 = GRAD_TELEMETRY 만 끔 · tog2 = A4 tog 다시(둘 다 끔) · '
  'defer = 텔레메트리 GPU 누적 · both = 누적 + 인자 검사 끔\n')
try:
    P('```\n' + open(os.path.join(O, 'Q1_compare.txt'), encoding='utf-8').read().strip() + '\n```\n')
except FileNotFoundError:
    P('- Q1_compare.txt 없음\n')

P('## Q2 평가 step 분해 (qr_off_s43, 평가 구간)\n')
P('- plain = 계측 없는 step. 구간 ms = sect 창(구간 앞뒤 cuda 동기화, 겹침이 없어져 plain 보다 조금 김). '
  '지표 기록·나머지 = sect step − env − 정책 − Woerner(= eval_ckpt 지표 계산·eval_scripted 타각 누적·프레임 쌓기·파이썬)')
P('- GPU % = plain 창 동안 nvidia-smi 표본 평균(0.1 s, 괄호 = 표본 수) · GPU 빈 ms = (1 − GPU %) × plain = 동기화·CPU 빈틈을 다 없애도 줄일 수 있는 최대치')
P('- 연산 = aten 연산 수(뷰 제외, GPU 출력) ≈ 커널 실행 수\n')
D = {(k, E): js(os.path.join(O, f'Q2_{k}_E{E}', 'summary.json')) for k in ('curve', 'main') for E in ES}
for kind, lab in (('curve', '곡선(eval_ckpt, 표본 행동)'), ('main', '주 평가(eval_scripted, 평균 행동)')):
    P(f'### {lab}\n')
    keys = list(groups({}).keys())
    P('| E | plain ms | dec/s | GPU % | GPU 빈 ms | VRAM MB | sect ms | ' + ' | '.join(keys) + ' | 동기화/step | 연산/step |')
    P('|' + '---|' * (9 + len(keys)))
    gp, pp = {k: [] for k in keys}, []
    for E in ES:
        d = D[(kind, E)]
        if not d or 'eval_plain' not in d:
            P(f'| {E} | 없음({why_missing(kind, E)}) |' + ' |' * (7 + len(keys)))
            continue
        pl, sy, se, op = d['eval_plain'], d.get('eval_sync', {}), d.get('eval_sect', {}), d.get('eval_ops', {})
        u, nu = util(pl)
        g = groups(se)
        pp.append((E, pl['step_ms']))
        if se:
            for k in keys:
                gp[k].append((E, g[k]))
        P(f"| {E} | {f(pl['step_ms'])} | {pl['dec_per_s']:.0f} | {f(u, 0)} ({nu}) | {f((1 - u / 100) * pl['step_ms'] if u is not None else None)} | "
          f"{f(pl.get('peak_mem_reserved_MB'), 0)} | {f(se.get('step_ms'))} | " + ' | '.join(f(g[k]) for k in keys)
          + f" | {f(sum(sy.get('sync_sites_per_unit', {}).values()), 0)} | {f(op.get('ops_total_per_step'), 0)} |")
    ft = fit(pp)
    if ft:
        a, b = ft
        P(f'\n- plain 맞춤: step ≈ {a:.1f} ms + {b * 1000:.1f} µs × E · 처리량 상한(E→∞) = 16 / b = {16 / b * 1000:.0f} dec/s\n')
        P('| 구간 | a (ms, E 무관) | b (µs/env) | env 당 몫(b 합 대비) | E=256 에서 ms | E=1024 에서 ms |\n|---|---|---|---|---|---|')
        fs = {k: fit(v) for k, v in gp.items()}
        bt = sum(x[1] for x in fs.values() if x) or float('nan')
        for k, x in fs.items():
            if x:
                P(f'| {k} | {x[0]:.1f} | {x[1] * 1000:.1f} | {100 * x[1] / bt:.0f} % | {x[0] + 256 * x[1]:.1f} | {x[0] + 1024 * x[1]:.1f} |')
        P(f'| 합(sect) | {sum(x[0] for x in fs.values() if x):.1f} | {bt * 1000:.1f} | 100 % | | |\n')
    else:
        P('')

P('### 레이더 상세 (주 평가 창, ops 창에서 잼)\n')
P('- 계산 방식(vessel_gym._radar): ray 360개 × 배마다, 대상 = 다른 배 전부(OBB slab 판정) + 장애물 원 K + 벽 4. '
  '**범위 밖 대상을 미리 거르지 않음** — 모든 (배, 다른 배, ray) 를 계산한 뒤 min. 다른 배 축은 임시 텐서 [E,N,Jc,360] fp32 를 12 MB 안으로 청크\n')
P('| E | 레이더 호출/step | 레이더 ms | ray 당 대상 | Jc(청크 폭) | 타선 루프 횟수 | 가장 큰 중간 텐서 | MB | 도달 거리 안 타선 쌍 % | env 연산/step |')
P('|---|---|---|---|---|---|---|---|---|---|')
for E in ES:
    d = D[('main', E)] or D[('curve', E)]
    if not d or 'eval_ops' not in d:
        P(f'| {E} | 없음 |' + ' |' * 8)
        continue
    op, se = d['eval_ops'], d.get('eval_sect', {})
    rd, big = op.get('radar', {}), op.get('largest_output', {}).get('env._radar', {})
    ops_env = sum(v for k, v in op.get('ops_per_step', {}).items() if k.startswith('env'))
    rf = op.get('radar_reach_pair_frac')
    P(f"| {E} | {f(se.get('section_calls_per_step', {}).get('env._radar'), 2)} | {f(se.get('sections_ms', {}).get('env._radar'))} | "
      f"{rd.get('targets_per_ray', '—')} | {rd.get('Jc', '—')} | {rd.get('ship_loop_iters', '—')} | {big.get('shape', '—')} {big.get('dtype', '')} "
      f"({big.get('op', '')}) | {f(big.get('MB'))} | {f(100 * rf if rf is not None else None)} | {ops_env:.0f} |")
P('\n- 도달 거리 = 레이더 범위 + 선체 반대각 + 1 m. 이보다 먼 타선은 어떤 ray 에서도 t ≥ 범위 → best(초기값 = 범위) 그대로 → 미리 걸러도 값이 같음(min 은 순서 무관)')
P('- 다른 구간의 가장 큰 출력 텐서(주 평가, E=1024):\n')
d = D[('main', 1024)] or D[('curve', 1024)]
if d and 'eval_ops' in d:
    for k, v in sorted(d['eval_ops'].get('largest_output', {}).items(), key=lambda kv: -kv[1]['MB'])[:8]:
        P(f"  - {k}: {v['shape']} {v['dtype']} {v['MB']:.1f} MB ({v['op']})")
P('')

P('### 동기화 위치 (sync 창: 호출/step · 그 호출에서 CPU 가 막힌 ms/step)\n')
P('- 막힌 시간 = CPU 가 GPU 의 앞 작업을 기다린 시간(이 동안 GPU 는 일하는 중). 동기화를 없애 줄일 수 있는 건 막힌 시간이 아니라 '
  '동기화 뒤 GPU 가 노는 시간(위 표 GPU 빈 ms 가 상한)\n')
for kind, lab in (('main', '주 평가'), ('curve', '곡선')):
    for E in (256, 1024):
        d = D[(kind, E)]
        if not d or 'eval_sync' not in d:
            continue
        sy = d['eval_sync']
        c, b = sy.get('sync_sites_per_unit', {}), sy.get('sync_blocked_ms_per_unit', {})
        met = sum(v for k, v in c.items() if any(m in k for m in METRIC_FILES))
        P(f"- {lab} E={E}: 동기화 {sum(c.values()):.0f}/step(지표 쪽 {met:.0f}) — "
          + ' · '.join(f"{k} {v:.0f}회 {b.get(k, 0):.2f} ms" for k, v in c.items()))
P('')

P('## Q3 파일럿 준비 (5 update, 판정에 안 씀)\n')
P('| 설정 | update 당 결정 | grad step/update | grad step ms(W1) | forward·backward·텔레·clip·Adam ms(W2) | update s | rollout s | 최고 VRAM MB | 결정 1M 당 update s | 비고 |')
P('|---|---|---|---|---|---|---|---|---|---|')
P('| 기준(A4, env 128·512×2) | 65,536 | 256 | 54.5(A W1) | 12.7·36.7·3.8·1.1·0.5 | 14.6 | 1.4 | 8,958(A) | 222.8 | _run_speed.sh A·A4 |')
for t in ('B', 'Be2', 'D'):
    d = js(os.path.join(O, f'Q3_{t}', 'summary.json'))
    log = os.path.join(O, f'Q3_{t}.log')
    txt = open(log, encoding='utf-8', errors='replace').read() if os.path.exists(log) else ''
    m = re.findall(r'roll=([0-9.]+)s upd=([0-9.]+)s', txt)
    note = '메모리 부족' if 'out of memory' in txt.lower() else ('' if m else (txt.strip().splitlines() or ['로그 없음'])[-1][:60])
    if not d or 'W1_plain' not in d:
        P(f'| {t} | | | | | | | | | {note or "결과 없음"} |')
        continue
    w1 = d['W1_plain']['ms_per_step']; w2 = d.get('W2_phases_ms_per_step', {})
    spu, dpu = d['steps_per_update'], d['decisions_per_update']
    av = d.get('argv', [])
    env = av[av.index('--envs') + 1] if '--envs' in av else '?'
    ph = '·'.join(f(w2.get(k)) for k in ('forward_loss_zero_grad', 'backward', 'telemetry_blind_gradnorm', 'clip', 'optimizer'))
    roll, upd = (float(m[-1][0]), float(m[-1][1])) if m else (None, None)
    P(f"| {t}(env {env}·{d['minibatch']}×{d['n_epoch']}) | {dpu:,} | {spu} | {f(w1)} | {ph} | {f(upd)} | {f(roll)} | "
      f"{f(d.get('peak_mem_reserved_MB'), 0)} | {f(upd / dpu * 1e6 if upd else None)} | {note} |")
P('\n- update s·rollout s = 5번째 update(VESSEL_TIMING). 결정 1M 당 update s = update s ÷ update 당 결정 × 1M. 학습 곡선은 파일럿에서')
