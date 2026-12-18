#!/usr/bin/env python
"""report_quick.py <out_quick> — _run_quick.sh 결과 정리(표준 라이브러리만, 2026-12-18).

Q1 비트 비교 원문 · Q2 평가 step 분해(E·스크립트별) + step = a + b·E 맞춤 + CUDA graph 바닥 추정 · Q3 파일럿 준비 표.
CUDA graph 바닥 = nvidia-smi GPU 사용률 × step 시간(커널은 그대로, CPU 실행·동기화 빈틈만 없앤 경우). 커널 길이는 이 기계에서 못 잼
(torch.profiler 가 CUPTI 커널 기록을 못 받음) → torch.compile(커널 합치기) 상한은 연산 수만 보고 숫자로 안 냄.
"""
import datetime as dt
import json, os, re, sys

O = sys.argv[1]
P = print
TF = '%Y/%m/%d %H:%M:%S.%f'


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
                    rows.append((dt.datetime.strptime(x[0], TF), float(x[1]), float(x[3])))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return rows


G = gpu_rows()


def util(w):
    """창 시각 안 nvidia-smi 표본의 GPU 사용률 평균(%) · 표본 수."""
    try:
        a, b = dt.datetime.strptime(w['t_start'], TF), dt.datetime.strptime(w['t_end'], TF)
    except Exception:
        return None, 0
    u = [r[1] for r in G if a <= r[0] <= b]
    return (sum(u) / len(u) if u else None), len(u)


def f(x, d=1):
    return '—' if x is None else f'{x:.{d}f}'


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

P('## Q2 평가 step 분해 (qr_off_s43, 평가 구간, ms/step)\n')
P('- plain = 계측 없는 step 시간. sect = 구간 앞뒤 cuda 동기화로 잰 시간(겹침이 없어져 plain 보다 조금 김). '
  '나머지 = sect step − env − 정책 − Woerner(= 지표 기록·프레임 쌓기·파이썬)')
P('- 동기화 = 호스트로 값을 받는 호출 수(item·tolist·float·bool…) · 연산 = aten 연산 수(뷰 제외, GPU 출력) ≈ 커널 실행 수')
P('- GPU 사용률 = 그 창 동안 nvidia-smi 표본 평균(0.1 s 간격, 표본 수 괄호). 바닥 = 사용률 × plain = CUDA graph 로 CPU 빈틈을 다 없앨 때\n')
fits = {}
for kind, lab in (('curve', '곡선(eval_ckpt, 표본 행동)'), ('main', '주 평가(eval_scripted, 평균 행동)')):
    P(f'### {lab}\n')
    P('| E | plain ms | dec/s | GPU % | 바닥 ms | VRAM MB | sect ms | env | ㄴ_substep | ㄴ_radar | ㄴ_reward | ㄴ기타 | 정책 | Woerner | 나머지 | 동기화 | 연산 | 연산 env·정책·W·나머지 |')
    P('|' + '---|' * 18)
    pts = []
    for E in (64, 256, 1024, 4096):
        d = js(os.path.join(O, f'Q2_{kind}_E{E}', 'summary.json'))
        if not d or 'eval_plain' not in d:
            log = os.path.join(O, f'Q2_{kind}_E{E}.log')
            why = ''
            if os.path.exists(log):
                t = open(log, encoding='utf-8', errors='replace').read()
                why = '메모리 부족' if 'out of memory' in t.lower() else (t.strip().splitlines() or [''])[-1][:80]
            P(f'| {E} | 없음 {why} |' + ' |' * 16)
            continue
        pl, se, op = d['eval_plain'], d.get('eval_sect', {}), d.get('eval_ops', {})
        u, nu = util(pl)
        sec = se.get('sections_ms', {})
        env = sec.get('env', 0.0)
        sub = {k: sec.get('env.' + k, 0.0) for k in ('_substep', '_radar', '_reward', '_build_obs', '_respawn')}
        pol = sec.get('comm_gather', 0.0) + sec.get('ctr_actor', 0.0)
        wo = sec.get('woerner.observe', 0.0) + sec.get('woerner.after_step', 0.0)
        ops = op.get('ops_per_step', {})
        oe = sum(v for k, v in ops.items() if k.startswith('env'))
        opo = ops.get('comm_gather', 0) + ops.get('ctr_actor', 0)
        ow = sum(v for k, v in ops.items() if k.startswith('woerner'))
        nsync = sum(se.get('sync_sites_per_unit', {}).values())
        pts.append((E, pl['step_ms']))
        P(f"| {E} | {f(pl['step_ms'])} | {pl['dec_per_s']:.0f} | {f(u, 0)} ({nu}) | {f(u / 100 * pl['step_ms'] if u is not None else None)} | "
          f"{f(pl.get('peak_mem_reserved_MB'), 0)} | {f(se.get('step_ms'))} | {f(env)} | {f(sub['_substep'])} | {f(sub['_radar'])} | "
          f"{f(sub['_reward'])} | {f(env - sum(sub.values()))} | {f(pol)} | {f(wo)} | {f(se.get('rest_ms'))} | {f(nsync, 0)} | "
          f"{f(op.get('ops_total_per_step'), 0)} | {oe:.0f}·{opo:.0f}·{ow:.0f}·{ops.get('rest', 0):.0f} |")
    if len(pts) >= 2:   # 최소제곱 step = a + b·E
        n = len(pts); mx = sum(e for e, _ in pts) / n; my = sum(s for _, s in pts) / n
        b = sum((e - mx) * (s - my) for e, s in pts) / sum((e - mx) ** 2 for e, _ in pts)
        a = my - b * mx
        fits[kind] = (a, b)
        P(f'\n- 맞춤 step ≈ {a:.1f} ms + {b * 1000:.1f} µs × E  (E 와 무관한 고정 비용 a, env 하나당 b). '
          f'결정 처리량 상한(E→∞) = 16 / b = {16 / b * 1000:.0f} dec/s\n')
    else:
        P('')

P('## Q3 파일럿 준비 (5 update, 판정에 안 씀)\n')
P('| 설정 | update 당 결정 | grad step/update | grad step ms(W1) | forward·backward·텔레·clip·Adam ms(W2) | update s | rollout s | 최고 VRAM MB | 결정 1M 당 update s | 비고 |')
P('|---|---|---|---|---|---|---|---|---|---|')
P('| 기준(A4, env 128·512×2) | 65,536 | 256 | 54.5(A W1) | 12.7·36.7·3.8·1.1·0.5 | 14.6 | 1.4 | 8,958(A) | 222.8 | _run_speed.sh A·A4 |')
for t in ('B', 'D'):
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
    ph = '·'.join(f(w2.get(k)) for k in ('forward_loss_zero_grad', 'backward', 'telemetry_blind_gradnorm', 'clip', 'optimizer'))
    roll, upd = (float(m[-1][0]), float(m[-1][1])) if m else (None, None)
    P(f"| {t}(env {d.get('argv', [])[d.get('argv', []).index('--envs') + 1] if '--envs' in d.get('argv', []) else '?'}·"
      f"{d['minibatch']}×{d['n_epoch']}) | {dpu:,} | {spu} | {f(w1)} | {ph} | {f(upd)} | {f(roll)} | "
      f"{f(d.get('peak_mem_reserved_MB'), 0)} | {f(upd / dpu * 1e6 if upd else None)} | {note} |")
P('\n- 결정 1M 당 update s = update 시간 ÷ update 당 결정 × 1M. 학습 전체 시간 ≈ (rollout + update) × update 수 — 결과(학습 곡선)는 파일럿에서')
