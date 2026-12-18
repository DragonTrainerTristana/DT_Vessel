#!/usr/bin/env python
"""report_speed.py — 2026-12-18 속도 측정 정리(표준 라이브러리만, 가벼움 → Mac·Windows 어디서나).

  python report_speed.py [out_dir] [python_dir]
  1) 옛 기록(Dropbox runs/2026-10-02_fig1/out/qr·qr2·qr3): 단계별 실제 dec/s · 동시 실행 여부 · 평가 규모 · 신뢰구간 하한 · 2배 폭 허용 시 시간
  2) out_dir 가 있으면 Windows 측정(_run_speed.sh): A·A4·B1·B2·B3·GPU
  python_dir = 지표 파서(runs_fig1/2026-10-01_scripted/summarize.parse_all)가 있는 클론 Python/ (기본 = Mac _dev_dyn/Python)
"""
import csv, datetime as dt, json, math, os, re, statistics as stt, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.normpath(os.path.join(HERE, '..', '2026-10-02_fig1', 'out'))
OUTD = sys.argv[1] if len(sys.argv) > 1 else None
PYD = sys.argv[2] if len(sys.argv) > 2 else os.path.normpath(os.path.join(HERE, '..', '..', '_dev_dyn', 'Python'))
sys.path.insert(0, os.path.join(PYD, 'runs_fig1', '2026-10-01_scripted'))
from summarize import parse_all  # noqa: E402  (Fig1 표와 같은 지표 파서)

P = print
STAGES = ('eval', 'curve', 'ext_eval', 'ext_curve')
RE_RUN = re.compile(r'\[run\] burnin=(\d+) dec=(\d+) drain=(\d+) .*envs=(\d+) vessels=(\d+)')
RE_PROG = re.compile(r'(burn-in|평가)\s+(\d+)/(\d+) 결정 .*경과 ([0-9.]+)분')
RE_DPS = re.compile(r'\] (\d+) dec/s, ETA')
RE_EPS = re.compile(r'\|\s+(\d+) eps \|\|')
RE_WN = re.compile(r'\[woerner-COLREGs\] score=\s*[\d.]+% \(n=(\d+)')
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
METRICS = [('vColl', '선박 충돌 %'), ('goal', '도착 %'), ('w_score', 'COLREGs Woerner 준수 %'), ('bin', 'COLREGs 이진 준수 %'),
           ('dcpa', 'DCPA(통과거리 중앙) m'), ('epReward', 'epReward')]


def t975(df):
    return T975[int(df) - 1] if 1 <= df <= 30 else 1.96


def read(p):
    with open(p, encoding='utf-8', errors='replace') as f:
        return f.read()


def fk(x):
    return '—' if x is None else f'{x / 1e3:.1f}k'


def job(path):
    """평가 결과 txt 하나 → 결정 수·에피소드·작업 안 구간 dec/s."""
    t = read(path)
    m = RE_RUN.search(t)
    if not m:
        return None
    burn, dec, drain, E, N = map(int, m.groups())
    d = {'E': E, 'N': N, 'burn': burn, 'dec': dec, 'drain': drain, 'steps': burn + dec + drain,
         'decisions': E * N * (burn + dec + drain)}    # drain 은 최대치로 잡음(상한)
    pr = [(k, int(a), float(mn)) for k, a, _, mn in RE_PROG.findall(t)]
    for ph in ('burn-in', '평가'):
        xs = [(a, mn) for k, a, mn in pr if k == ph]
        if len(xs) >= 2 and xs[-1][1] > xs[0][1]:
            d[ph] = (xs[-1][0] - xs[0][0]) * E * N / ((xs[-1][1] - xs[0][1]) * 60)
    f = RE_DPS.search(t)
    d['first_dps'] = int(f.group(1)) if f else None
    d['elapsed95_min'] = pr[-1][2] if pr else None
    e = RE_EPS.search(t)
    d['eps'] = int(e.group(1)) if e else None
    w = RE_WN.search(t)
    d['w_n'] = int(w.group(1)) if w else None
    return d


def timeline(run):
    st, out = {}, {}
    for ln in read(os.path.join(FIG, run, '_timeline.txt')).splitlines():
        m = re.match(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (시작|끝) (\S+)$', ln)
        if m:
            t = dt.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
            if m.group(2) == '시작':
                st[m.group(3)] = t
            elif m.group(3) in st:
                out[m.group(3)] = (t - st[m.group(3)]).total_seconds()
    return out


def stage_jobs(run, stage):
    p = os.path.join(FIG, run, f'_{stage}.log')
    if not os.path.exists(p):
        return []
    names = re.findall(r'^\s+(\S+\.txt) → GPU', read(p), re.M)
    if stage == 'eval':   # phase1 lr_/lrm_ 는 extend 의 keep16 단계에서 lr16_/lrm16_ 로 옮겨짐
        names = [re.sub(r'^(lrm?)_', r'\g<1>16_', n) for n in names]
    return [os.path.join(FIG, run, n) for n in names]


def history():
    P('## 1. 옛 기록 — DESKTOP qr·qr2·qr3 (Dropbox 사본)\n')
    P('### 1-1. 단계별 실제 dec/s · 동시 실행 여부 (B1·B3)\n')
    P('- 결정 수 = envs × 16척 × (burn-in + 평가 + drain 최대) = GPU 가 돈 결정 전부(점수 안 매기는 burn-in 포함, drain 은 상한)')
    P('- 작업 안 dec/s = 진행 줄(0.1분 단위) 처음–끝 차분. 단계 dec/s = 결정 합 / 단계 벽시계(시작·적재·마무리·런처 sleep 20 s 포함)')
    P('- 동시 여부 = 작업 첫 dec/s 중앙값(혼자 ≈ 53–66k, 같이 돌면 12–17k)\n')
    P('| 실행 | 단계 | 작업 | 벽시계 분 | 결정 합 M | 단계 dec/s | 작업 burn-in dec/s | 작업 평가 창 dec/s | 첫 dec/s 중앙 | 판정 |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    scale = []
    for run in ('qr', 'qr2', 'qr3'):
        if not os.path.isdir(os.path.join(FIG, run)):
            continue
        tl = timeline(run)
        for sg in STAGES:
            js = [j for j in (job(p) for p in stage_jobs(run, sg) if os.path.exists(p)) if j]
            if not js or sg not in tl:
                continue
            tot = sum(j['decisions'] for j in js)

            def med(k):
                v = [j[k] for j in js if j.get(k)]
                return stt.median(v) if v else None
            fd = med('first_dps')
            seq = bool(fd and fd > 40000)
            P(f"| {run} | {sg} | {len(js)} | {tl[sg] / 60:.0f} | {tot / 1e6:.0f} | {fk(tot / tl[sg])} | {fk(med('burn-in'))} | "
              f"{fk(med('평가'))} | {fk(fd)} | {'혼자(순차)' if seq else '동시'} |")
            scale.append((run, sg, js, tl[sg], seq, med('burn-in'), med('평가')))
    P('')
    P('### 1-2. 평가 규모 (3번 자료)\n')
    P('| 실행 | 단계 | 점(작업) 수 | 에이전트당 결정 burn-in + 평가 + drain 최대 | 점당 에피소드(중앙) | 점당 Woerner 조우(중앙) | 순차 기준 점당 분 |')
    P('|---|---|---|---|---|---|---|')
    for run, sg, js, wall, seq, _, _ in scale:
        j0 = js[0]
        eps = [j['eps'] for j in js if j['eps']]
        wn = [j['w_n'] for j in js if j['w_n']]
        P(f"| {run} | {sg} | {len(js)} | {j0['burn']} + {j0['dec']} + {j0['drain']} | {int(stt.median(eps)) if eps else '—'} | "
          f"{int(stt.median(wn)) if wn else '—'} | {wall / 60 / len(js):.1f}{'' if seq else ' (동시 실행)'} |")
    P('\n- 시드당: 주 평가 8개(lr·lrm × off·comm × 16M·24M) · 곡선 25점 = trunk 5(2·4·6·8·9.04M) + 갈래 2팔 × 5(10·12·14·16·16.0563M)'
      ' + 연장 2팔 × 5(18·20·22·24·24.0517M)')
    P('- ★끝 모델 점 16.0563M·24.0517M 출력이 step16M·step24M 과 글자까지 같음(qr·qr2·qr3 × off·comm 6쌍 모두) = 같은 모델을 두 번 잼.'
      ' 3aa51b9 의 건너뛰기(cmp -s 바이트 비교)는 두 파일 바이트가 달라 안 걸림 → 시드당 중복 4점(곡선 25점 중)')
    P('\n### 1-3. 95 % 신뢰구간 폭 — 옛 기록으로는 하한만\n')
    P('- 로그에 남은 건 실행마다 합친 지표 하나뿐(env·에피소드별 값 없음, 같은 모델을 다른 평가 시드로 잰 반복 없음) → env·시드로 묶은 신뢰구간 계산 불가')
    P('- 아래 = 에피소드(또는 조우)가 서로 독립이라 놓은 이항 반폭 = **실제보다 좁은 하한**. DCPA·epReward 는 분산이 로그에 없어 하한도 없음')
    P('- 실제 폭(평가 시드 단위) = Windows B2 반복(2절)\n')
    P('| 실행 | 파일 | 에피소드 | 도착 % ± 하한 | 선박 충돌 % ± 하한 | Woerner % ± 하한 (n 조우) |\n|---|---|---|---|---|---|')

    def hb(pct, nn):
        return f'{pct:.1f} ± {196 * math.sqrt(pct / 100 * (1 - pct / 100) / nn):.2f}' if pct is not None and nn else '—'
    for run in ('qr', 'qr2', 'qr3'):
        d = os.path.join(FIG, run)
        if not os.path.isdir(d):
            continue
        for f in (f'lrm_{run}_off', f'lrm_{run}_comm', f'curve_{run}_off'):
            cands = sorted(x for x in os.listdir(d) if x.startswith(f + '_s') and x.endswith('.txt'))
            if f.startswith('curve'):
                cands = [x for x in cands if x.endswith('_24M.txt')]
            if not cands:
                continue
            p = os.path.join(d, cands[0])
            r, j = parse_all(p), job(p) or {}
            P(f"| {run} | {cands[0]} | {j.get('eps')} | {hb(r.get('goal'), j.get('eps'))} | {hb(r.get('vColl'), j.get('eps'))} | "
              f"{hb(r.get('w_score'), j.get('w_n'))} ({j.get('w_n')}) |")
    # 1-4 2배 폭 허용 시 시간
    P('\n### 1-4. 신뢰구간 폭을 2배까지 허용하면 (가정: 폭 ∝ 1/√점수 결정 수 → 점수 창 1/4)\n')
    P('- 시간 = 에이전트당 결정 × 순차 실행 작업 안 dec/s(burn-in·평가 창 따로) — 적재·시작 수십 초 빼고 잰 값')
    P('- drain 은 창 끝 미완 에피소드만 마감 → 최대치로 잡음(상한). burn-in 줄이는 안은 B2 의 env 1024·burn-in 600 팔이 같은지 봐야 씀\n')
    P('| 단계 | 안 | 에이전트당 결정 | 점당 분(추정) | 지금 대비 |\n|---|---|---|---|---|')
    ref = {}
    for run, sg, js, wall, seq, rb, re_ in scale:
        if seq and rb and re_ and sg.replace('ext_', '') not in ref:
            ref[sg.replace('ext_', '')] = (js[0], rb, re_)
    for sg, (j0, rb, re_) in ref.items():
        E, N, b, d, dr = j0['E'], j0['N'], j0['burn'], j0['dec'], j0['drain']

        def mins(bb, dd, rr):
            return E * N * (bb / rb + (dd + rr) / re_) / 60
        base = mins(b, d, dr)
        for lab, bb, dd in (('지금', b, d), ('점수 창 1/4 · burn-in 그대로', b, d // 4), ('점수 창 1/4 · burn-in 1/4', b // 4, d // 4)):
            m = mins(bb, dd, dr)
            P(f'| {sg} (env {E}) | {lab} | {bb} + {dd} + {dr} | {m:.1f} | {100 * (m / base - 1):+.0f} % |')
    P('\n- 시드당 합(추정) = 곡선 점당 분 × 25 + 주 평가 분 × 8. 1/4 가정이 맞는지(지표가 그대로인지)는 2절 B2 와 따로 확인할 것')
    P('')


def num(p):
    try:
        return json.load(open(p, encoding='utf-8'))
    except Exception:
        return None


def sync_table(w, title):
    sc = w.get('sync_cost_per_unit') or {}
    if not sc:
        return
    P(f'\n{title} — 동기화 호출별(단위당): 막힌 ms = 호출 안에서 GPU 기다림 · 뒤 GPU 쉼 ms = 호출 뒤 다음 GPU 작업까지 GPU 가 논 시간(50 ms 상한)\n')
    P('| 호출 위치 | 호출 | 막힌 ms | 뒤 GPU 쉼 ms | 쉼 / 창 벽시계 % |\n|---|---|---|---|---|')
    for k, v in list(sc.items())[:12]:
        P(f"| {k} | {v['calls']:.1f} | {v['blocked_ms']:.2f} | {v['gpu_idle_after_ms']:.2f} | "
          f"{100 * v['gpu_idle_after_ms'] / w['wall_ms_per_unit']:.1f} |")


def timing_lines(p):
    return re.findall(r'\| (\d+) dec/s \| roll=([0-9.]+)s upd=([0-9.]+)s', read(p)) if os.path.exists(p) else []


def measured(o):
    P(f'## 2. Windows 측정 ({o})\n')
    if os.path.exists(os.path.join(o, 'env.txt')):
        P('```\n' + read(os.path.join(o, 'env.txt')).strip() + '\n```\n')
    ph = read(os.path.join(o, 'phases.txt')) if os.path.exists(os.path.join(o, 'phases.txt')) else ''
    a = num(os.path.join(o, 'A_train', 'summary.json'))
    if a:
        P('### A. 학습 update\n')
        for i, (d, r, u) in enumerate(timing_lines(os.path.join(o, 'A_train.log'))):
            tag = '창 영향 있음(W1–W3 포함)' if i == 0 else '창 영향 없음'
            P(f'- TIMING 줄 {i + 1}: {d} dec/s · rollout {r} s · update {u} s · update 비율 {100 * float(u) / (float(r) + float(u)):.0f} % ({tag})')
        P(f"- update 당 grad step {a['steps_per_update']}개 = 미니배치 {a['minibatch']} × epoch {a['n_epoch']}, 결정 {a['decisions_per_update']}")
        w1 = (a.get('W1_plain') or {}).get('ms_per_step')
        if w1:
            P(f'- W1 grad step 1번 = **{w1:.1f} ms** (계측 없음)')
        phs = a.get('W2_phases_ms_per_step')
        if phs:
            P('- W2 단계별(경계마다 동기화) ms: ' + ' · '.join(f'{k} {v:.1f}' for k, v in phs.items()))
        w3 = a.get('W3_profile')
        if w3:
            P(f"- W3 profiler(계측 부담 포함): {w3['wall_ms_per_unit']:.1f} ms/step · GPU 바쁨 {w3.get('gpu_busy_pct') and round(w3['gpu_busy_pct'])} % "
              f"· GPU 커널 {w3.get('gpu_ms_per_unit') and round(w3['gpu_ms_per_unit'], 1)} ms/step")
            P('- 호스트 동기화류 연산/step: ' + ', '.join(f'{k} {v:.1f}' for k, v in w3['host_sync_like_per_unit'].items()))
            sync_table(w3, '#### W3 grad step')
            moe = [v for k, v in (w3.get('sync_cost_per_unit') or {}).items() if 'networks.py:175' in k]
            if moe:
                idle = sum(v['gpu_idle_after_ms'] for v in moe)
                blk = sum(v['blocked_ms'] for v in moe)
                P(f"\n- ★MoE tolist(networks.py:175): 호출 {sum(v['calls'] for v in moe):.1f}/step · 뒤 GPU 쉼 {idle:.2f} ms · 막힌 {blk:.2f} ms"
                  f" → W3 창 벽시계의 {100 * idle / w3['wall_ms_per_unit']:.1f} %(쉼) / {100 * (idle + blk) / w3['wall_ms_per_unit']:.1f} %(쉼 + 막힘, 상한)"
                  + (f" · W1 {w1:.1f} ms 기준 쉼 {100 * idle / w1:.1f} %" if w1 else ''))
                P('- 막힌 시간은 앞서 쌓인 GPU 작업을 기다린 것 → 동기화를 없애도 그만큼 다 줄지 않음. 줄어드는 몫의 추정 = 뒤 GPU 쉼')
            P('\n| 구간 | 호출/step | CPU ms/step | GPU ms/step |\n|---|---|---|---|')
            for k, v in list(w3['ranges_per_unit'].items())[:14]:
                P(f"| {k} | {v['calls']:.1f} | {v['cpu_ms']:.2f} | {v['gpu_ms']:.2f} |")
        if a.get('peak_mem_alloc_MB'):
            P(f"\n- torch 최대 할당 {a['peak_mem_alloc_MB']:.0f} MB · 예약 {a['peak_mem_reserved_MB']:.0f} MB")
        if os.path.exists(os.path.join(o, 'A_vs_qr_trunk.txt')):
            P('- qr_ trunk 와 env 대조: ' + read(os.path.join(o, 'A_vs_qr_trunk.txt')).strip().replace('\n', ' / ')[:600])
        P('')
    if os.path.exists(os.path.join(o, 'A4_compare.txt')):
        P('### A4. 인자 검사 끄기 + GRAD_TELEMETRY=0 — 숫자 불변·속도 (5 update)\n')
        for ln in read(os.path.join(o, 'A4_compare.txt')).splitlines():
            P(f'- {ln}')
        for t in ('base', 'base2', 'tog'):
            tm = timing_lines(os.path.join(o, f'A4_{t}.log'))
            if tm:
                P(f'- {t}: {tm[-1][0]} dec/s · rollout {tm[-1][1]} s · update {tm[-1][2]} s')
        P('- 판정: base vs base2 가 비트 같고 base vs tog 도 비트 같아야 C 후보. base vs base2 가 다르면 GPU 비결정성 → 비트 비교 못 함(곡선·지표로만 봄)')
        P('- GRAD_TELEMETRY=0 이면 [grad]·[ppo] approx_kl 줄이 안 나옴(보고서 몇 개가 이 줄을 읽음)\n')
    b = num(os.path.join(o, 'B1_eval_prof', 'summary.json'))
    if b:
        P('### B1. 평가 결정 1번 (env 256 × 16척, profiler 부담 포함)\n')
        P('| 창 | dec/s | ms/결정 | GPU 바쁨 % | GPU ms/결정 | env.step GPU | comm_gather GPU | ControlActor GPU | 나머지 GPU(지표 계산 등) |')
        P('|---|---|---|---|---|---|---|---|---|')
        for t in ('burnin_window', 'eval_window'):
            w = b.get(t)
            if not w:
                continue
            r = w.get('ranges_per_unit', {})

            def g(k):
                return r.get(k, {}).get('gpu_ms', 0.0)
            gt = w.get('gpu_ms_per_unit') or 0.0
            P(f"| {t} | {fk(w['dec_per_s'])} | {w['wall_ms_per_unit']:.1f} | {w.get('gpu_busy_pct') and round(w['gpu_busy_pct'])} | {gt:.1f} | "
              f"{g('env.step'):.1f} | {g('comm_gather'):.1f} | {g('mod.ControlActor'):.1f} | {gt - g('env.step') - g('comm_gather') - g('mod.ControlActor'):.1f} |")
        for t in ('burnin_window', 'eval_window'):
            if b.get(t):
                sync_table(b[t], f'#### {t}')
        P('')
    P('### B2. 처리량 탐침 (dec/s)\n')
    P('| envs | burn-in 창 | 평가 창 | 탐침 rc |\n|---|---|---|---|')
    for E in (64, 256, 1024, 4096):
        s = num(os.path.join(o, f'B2_probe_E{E}', 'summary.json')) or {}
        rc = re.search(rf'B2_probe_E{E} 끝 rc=(\d+)', ph)
        P(f"| {E} | {fk(s.get('burnin_window', {}).get('dec_per_s'))} | {fk(s.get('eval_window', {}).get('dec_per_s'))} | {rc and rc.group(1)} |")
    tp = os.path.join(o, 'B2_main_times.txt')
    if os.path.exists(tp):
        P('\n### B2. 주 평가(lrm) 총 결정 수 고정 — env 256 × (burn-in 2400 + 평가 10000) vs env 1024 × (600 + 2500)\n')
        runs = {}
        for ln in read(tp).splitlines():
            m = re.match(r'(E\d+)_s(\d+) envs=\d+ burnin=\d+ dec=\d+ seed=\d+ rc=(\d+) wall_s=(\d+)', ln)
            if not m:
                continue
            cond, sd, rc, w = m.groups()
            f = os.path.join(o, f'B2_main_{cond}_s{sd}.txt')
            if rc != '0' or not os.path.exists(f):
                P(f'- {cond} s{sd}: rc={rc} → 제외')
                continue
            r = parse_all(f)
            r['wall'] = int(w)
            r['eps'] = (job(f) or {}).get('eps')
            runs.setdefault(cond, {})[int(sd)] = r
        A_, B_ = runs.get('E256', {}), runs.get('E1024', {})
        if A_ and B_:
            P(f"- 평가 시드: E256 {sorted(A_)} · E1024 {sorted(B_)} · 평균 벽시계 E256 {stt.mean([r['wall'] for r in A_.values()]) / 60:.1f} 분"
              f" · E1024 {stt.mean([r['wall'] for r in B_.values()]) / 60:.1f} 분 · 평균 에피소드 E256 "
              f"{stt.mean([r['eps'] or 0 for r in A_.values()]):.0f} · E1024 {stt.mean([r['eps'] or 0 for r in B_.values()]):.0f}")
        P('- 한 번 반폭 = t(0.975, n−1) × 평가 시드 간 SD = **지금 평가 한 번의 95 % 신뢰구간 반폭(평가 시드 단위로 묶음)**')
        P('- 같음 판정(보고용, 최종은 저자): 평균 차 95 % CI(Welch)가 0 을 포함하고 |차| ≤ E256 한 번 반폭')
        P('- env 1024 쪽은 에이전트당 창이 1/4 → burn-in(2400 → 600)과 창 끝 절단(drain 0, 긴 에피소드가 더 많이 잘림)도 같이 바뀜. 다르면 원인 후보 = 이 둘\n')
        P('| 지표 | E256 평균 ± 한 번 반폭 (시드별) | E1024 평균 ± 한 번 반폭 (시드별) | 차 (95 % CI) | 같음? |\n|---|---|---|---|---|')
        for k, lab in METRICS:
            x = [A_[s][k] for s in sorted(A_) if A_[s].get(k) is not None]
            y = [B_[s][k] for s in sorted(B_) if B_[s].get(k) is not None]
            if len(x) < 2 or len(y) < 2:
                P(f'| {lab} | n/a | n/a | n/a | n/a |')
                continue
            mx, my, sx, sy = stt.mean(x), stt.mean(y), stt.stdev(x), stt.stdev(y)
            hx, hy = t975(len(x) - 1) * sx, t975(len(y) - 1) * sy
            se = math.sqrt(sx ** 2 / len(x) + sy ** 2 / len(y))
            df = se ** 4 / ((sx ** 2 / len(x)) ** 2 / (len(x) - 1) + (sy ** 2 / len(y)) ** 2 / (len(y) - 1)) if se > 0 else 1
            d, hd = my - mx, t975(max(1, math.floor(df))) * se
            same = (d - hd <= 0 <= d + hd) and abs(d) <= hx
            P(f"| {lab} | {mx:.2f} ± {hx:.2f} ({', '.join(f'{v:.1f}' for v in x)}) | {my:.2f} ± {hy:.2f} ({', '.join(f'{v:.1f}' for v in y)}) | "
              f"{d:+.2f} ({d - hd:+.2f}, {d + hd:+.2f}) | {'같음' if same else '다름'} |")
        P('\n- COLREGs 위반율 = 100 − 준수율 (반폭 같음)')
    P('')
    m3 = os.path.join(o, 'B3_mtimes.txt')
    if os.path.exists(m3):
        P('### B3. 평가 작업 끝난 시각(클론 원본) + 작업 길이 → 겹침\n')
        P('| 실행 | 끝 시각 | 파일 | 시작 추정(끝 − 95 % 경과) | 첫 dec/s |\n|---|---|---|---|---|')
        for ln in read(m3).splitlines():
            r, d, t, f = ln.split(maxsplit=3)
            j = job(os.path.join(FIG, r, f)) if os.path.exists(os.path.join(FIG, r, f)) else None
            end = dt.datetime.strptime(f'{d} {t}', '%Y-%m-%d %H:%M:%S')
            st = (end - dt.timedelta(minutes=j['elapsed95_min'])).strftime('%H:%M') if j and j['elapsed95_min'] else '—'
            P(f"| {r} | {d} {t} | {f} | ≤ {st} | {fk(j and j['first_dps'])} |")
        P('')
    gp = os.path.join(o, 'gpu.csv')
    if os.path.exists(gp) and ph:
        P('### A3. nvidia-smi (0.5 s) 구간별\n')
        rows = []
        for r in csv.reader(open(gp, encoding='utf-8', errors='replace')):
            try:
                rows.append((dt.datetime.strptime(r[0].strip(), '%Y/%m/%d %H:%M:%S.%f'), float(r[1]), float(r[3]), float(r[4])))
            except Exception:
                pass
        mk = [(dt.datetime.strptime(' '.join(ln.split()[:2]), '%Y/%m/%d %H:%M:%S.%f'), ' '.join(ln.split()[2:]))
              for ln in ph.splitlines() if ln.strip()]
        P('| 구간 | 표본 | GPU 사용률 평균 % | 중앙 % | VRAM 최대 MB | VRAM 총 MB |\n|---|---|---|---|---|---|')
        for (t0, n0), (t1, _) in zip(mk, mk[1:]):
            if not n0.endswith('시작'):
                continue
            xs = [r for r in rows if t0 <= r[0] <= t1]
            if xs:
                u = [r[1] for r in xs]
                P(f"| {n0[:-3]} | {len(xs)} | {stt.mean(u):.0f} | {stt.median(u):.0f} | {max(r[2] for r in xs):.0f} | {xs[0][3]:.0f} |")
        P('')


if __name__ == '__main__':
    P('# 2026-12-18 속도 측정 정리 (report_speed.py)\n')
    history()
    if OUTD and os.path.isdir(OUTD):
        measured(OUTD)
