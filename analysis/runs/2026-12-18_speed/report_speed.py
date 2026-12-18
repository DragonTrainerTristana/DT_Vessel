#!/usr/bin/env python
"""report_speed.py — 2026-12-18 속도 측정 정리(표준 라이브러리만, 가벼움 → Mac·Windows 어디서나).

  python report_speed.py [out_dir]
  1) 옛 기록(Dropbox runs/2026-10-02_fig1/out/qr·qr2·qr3): 평가·곡선 단계별 실제 dec/s · 작업당 burn-in/평가 창 dec/s · 동시 실행 여부
  2) out_dir 가 있으면 Windows 측정(_run_speed.sh) A·B1·B2·B3·GPU 표
"""
import csv, datetime as dt, json, os, re, statistics as stt, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.normpath(os.path.join(HERE, '..', '2026-10-02_fig1', 'out'))
OUTD = sys.argv[1] if len(sys.argv) > 1 else None
P = print
STAGES = ('eval', 'curve', 'ext_eval', 'ext_curve')
RE_RUN = re.compile(r'\[run\] burnin=(\d+) dec=(\d+) drain=(\d+) .*envs=(\d+) vessels=(\d+)')
RE_PROG = re.compile(r'(burn-in|평가)\s+(\d+)/(\d+) 결정 .*경과 ([0-9.]+)분')
RE_DPS = re.compile(r'\] (\d+) dec/s, ETA')
RE_CENS = re.compile(r'\[censored\] 창 끝 미완 에피소드 (\d+)개')


def read(p):
    with open(p, encoding='utf-8', errors='replace') as f:
        return f.read()


def job(path):
    """평가 결과 txt 하나 → 결정 수·작업 안 구간 dec/s."""
    t = read(path)
    m = RE_RUN.search(t)
    if not m:
        return None
    burn, dec, drain, E, N = map(int, m.groups())
    cens = RE_CENS.search(t)
    # drain 은 남은 에피소드가 있으면 최대치까지 돎(잔여 > 0) — 잔여 0 이면 실제 사용량 모름 → 최대치로 상한
    used = drain
    d = {'E': E, 'N': N, 'steps': burn + dec + used, 'decisions': E * N * (burn + dec + used),
         'drain_full': bool(cens and int(cens.group(1)) > 0) or drain == 0}
    pr = [(k, int(a), float(mn)) for k, a, _, mn in RE_PROG.findall(t)]
    for ph in ('burn-in', '평가'):
        xs = [(a, mn) for k, a, mn in pr if k == ph]
        if len(xs) >= 2 and xs[-1][1] > xs[0][1]:
            d[ph] = (xs[-1][0] - xs[0][0]) * E * N / ((xs[-1][1] - xs[0][1]) * 60)
    f = RE_DPS.search(t)
    d['first_dps'] = int(f.group(1)) if f else None
    d['elapsed95_min'] = pr[-1][2] if pr else None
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


def fk(x):
    return '—' if x is None else f'{x / 1e3:.1f}k'


def history():
    P('## 1. 옛 기록 — DESKTOP qr·qr2·qr3 평가 단계 (Dropbox 사본)\n')
    P('- 결정 수 = envs × 16척 × (burn-in + 평가 + drain). 점수 매긴 에피소드만이 아니라 GPU 가 실제로 돈 결정 전부(burn-in·잘린 에피소드 포함)')
    P('- 작업 안 dec/s = 진행 줄(0.1분 단위) 처음–끝 차분 → 시작·마무리 시간 빠짐. 단계 dec/s = 결정 합 / 단계 벽시계(시작·적재·마무리·런처 sleep 20 s 포함)')
    P('- 동시 여부 = 작업 첫 dec/s 중앙값(혼자 ≈ 53–66k, 같이 돌면 14–25k)\n')
    P('| 실행 | 단계 | 작업 | 벽시계 분 | 결정 합 M | 단계 dec/s | 작업 burn-in dec/s | 작업 평가 창 dec/s | 첫 dec/s 중앙 | 판정 |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    for run in ('qr', 'qr2', 'qr3'):
        if not os.path.isdir(os.path.join(FIG, run)):
            continue
        tl = timeline(run)
        for sg in STAGES:
            js = [j for j in (job(p) for p in stage_jobs(run, sg) if os.path.exists(p)) if j]
            if not js or sg not in tl:
                continue
            tot = sum(j['decisions'] for j in js)
            med = lambda k: stt.median([j[k] for j in js if j.get(k)]) if any(j.get(k) for j in js) else None  # noqa: E731
            fd = med('first_dps')
            P(f"| {run} | {sg} | {len(js)} | {tl[sg] / 60:.0f} | {tot / 1e6:.0f} | {fk(tot / tl[sg])} | {fk(med('burn-in'))} | "
              f"{fk(med('평가'))} | {fk(fd)} | {'혼자(순차)' if fd and fd > 40000 else '동시'} |")
    P('')


def num(p):
    try:
        return json.load(open(p, encoding='utf-8'))
    except Exception:
        return None


def measured(o):
    P(f'## 2. Windows 측정 ({o})\n')
    if os.path.exists(os.path.join(o, 'env.txt')):
        P('```\n' + read(os.path.join(o, 'env.txt')).strip() + '\n```\n')
    # A
    a = num(os.path.join(o, 'A_train', 'summary.json'))
    if a:
        P('### A. 학습 update\n')
        log = read(os.path.join(o, 'A_train.log')) if os.path.exists(os.path.join(o, 'A_train.log')) else ''
        tm = re.findall(r'\| (\d+) dec/s \| roll=([0-9.]+)s upd=([0-9.]+)s', log)
        for i, (d, r, u) in enumerate(tm):
            tag = '창 영향 있음(W2·W3 포함)' if i == 0 else '창 영향 없음'
            P(f'- TIMING 줄 {i + 1}: {d} dec/s · rollout {r} s · update {u} s · update 비율 {100 * float(u) / (float(r) + float(u)):.0f} % ({tag})')
        P(f"- update 당 grad step {a['steps_per_update']}개 = 미니배치 {a['minibatch']} × epoch {a['n_epoch']}, 결정 {a['decisions_per_update']}")
        if 'W1_plain' in a:
            P(f"- W1 grad step 1번 = **{a['W1_plain']['ms_per_step']:.1f} ms** (동기화 없음)")
        ph = a.get('W2_phases_ms_per_step')
        if ph:
            P('- W2 단계별(경계마다 동기화) ms: ' + ' · '.join(f'{k} {v:.1f}' for k, v in ph.items()))
        w3 = a.get('W3_profile')
        if w3:
            P(f"- W3 profiler: {w3['wall_ms_per_unit']:.1f} ms/step · GPU 바쁨 {w3.get('gpu_busy_pct') and round(w3['gpu_busy_pct'])} % "
              f"· GPU 커널 {w3.get('gpu_ms_per_unit') and round(w3['gpu_ms_per_unit'], 1)} ms/step")
            P('- 호스트 동기화류 호출/step: ' + ', '.join(f'{k} {v:.1f}' for k, v in w3['host_sync_like_per_unit'].items()))
            P('- 동기화 호출 위치/step: ' + '; '.join(f'{k} ×{v:.1f}' for k, v in list(w3.get('sync_sites_per_unit', {}).items())[:10]))
            P('\n| 구간 | 호출/step | CPU ms/step | GPU ms/step |\n|---|---|---|---|')
            for k, v in list(w3['ranges_per_unit'].items())[:14]:
                P(f"| {k} | {v['calls']:.1f} | {v['cpu_ms']:.2f} | {v['gpu_ms']:.2f} |")
        if a.get('peak_mem_alloc_MB'):
            P(f"\n- torch 최대 할당 {a['peak_mem_alloc_MB']:.0f} MB · 예약 {a['peak_mem_reserved_MB']:.0f} MB")
        if os.path.exists(os.path.join(o, 'A_vs_qr_trunk.txt')):
            P('- qr_ trunk 와 env 대조: ' + read(os.path.join(o, 'A_vs_qr_trunk.txt')).strip().replace('\n', ' / ')[:600])
        P('')
    # B1
    b = num(os.path.join(o, 'B1_eval_prof', 'summary.json'))
    if b:
        P('### B1. 평가 결정 1번 (env 256 × 16척)\n')
        P('| 창 | dec/s | ms/결정 | GPU 바쁨 % | GPU ms/결정 | env.step GPU | comm_gather GPU | ControlActor GPU | 나머지 GPU(지표 계산 등) |')
        P('|---|---|---|---|---|---|---|---|---|')
        for t in ('burnin_window', 'eval_window'):
            w = b.get(t)
            if not w:
                continue
            r = w.get('ranges_per_unit', {})
            g = lambda k: r.get(k, {}).get('gpu_ms', 0.0)  # noqa: E731
            gt = w.get('gpu_ms_per_unit') or 0.0
            P(f"| {t} | {fk(w['dec_per_s'])} | {w['wall_ms_per_unit']:.1f} | {w.get('gpu_busy_pct') and round(w['gpu_busy_pct'])} | {gt:.1f} | "
              f"{g('env.step'):.1f} | {g('comm_gather'):.1f} | {g('mod.ControlActor'):.1f} | {gt - g('env.step') - g('comm_gather') - g('mod.ControlActor'):.1f} |")
        for t in ('burnin_window', 'eval_window'):
            w = b.get(t) or {}
            P(f"- {t} 동기화/결정: " + ', '.join(f'{k} {v:.1f}' for k, v in w.get('host_sync_like_per_unit', {}).items())
              + ' · 위치: ' + '; '.join(f'{k} ×{v:.1f}' for k, v in list(w.get('sync_sites_per_unit', {}).items())[:8]))
        P('')
    # B2
    P('### B2. 평가 env 수\n')
    P('| envs | 처리량 burn-in | 처리량 평가 창 | 최대 할당 MB | 탐침 rc |\n|---|---|---|---|---|')
    ph = read(os.path.join(o, 'phases.txt')) if os.path.exists(os.path.join(o, 'phases.txt')) else ''
    for E in (256, 1024, 4096):
        s = num(os.path.join(o, f'B2_probe_E{E}', 'summary.json')) or {}
        rc = re.search(rf'B2_probe_E{E} 끝 rc=(\d+)', ph)
        bw, ew = s.get('burnin_window', {}), s.get('eval_window', {})
        P(f"| {E} | {fk(bw.get('dec_per_s'))} | {fk(ew.get('dec_per_s'))} | {ew.get('peak_mem_alloc_MB') and round(ew['peak_mem_alloc_MB'])} | {rc and rc.group(1)} |")
    tp = os.path.join(o, 'B2_full_times.txt')
    if os.path.exists(tp):
        P('\n| 정식 평가 | envs | rc | 벽시계 분 | 결정 합 M | dec/s | 에피소드 | 주 지표 줄 |\n|---|---|---|---|---|---|---|---|')
        main = {}
        for ln in read(tp).splitlines():
            tag, e, rc, w = re.match(r'(\S+) envs=(\d+) rc=(\d+) wall_s=(\d+)', ln).groups()
            f = os.path.join(o, f'B2_full_{tag}.txt')
            j = job(f) if os.path.exists(f) else None
            ml = re.search(r'^\S+\.pt\s+\|.*$', read(f), re.M) if os.path.exists(f) else None
            main[tag] = f
            eps = re.search(r'\| +(\d+) eps', ml.group(0)) if ml else None
            P(f"| {tag} | {e} | {rc} | {int(w) / 60:.1f} | {j and round(j['decisions'] / 1e6)} | {j and fk(j['decisions'] / int(w))} | "
              f"{eps and eps.group(1)} | `{ml.group(0)[:150] if ml else '—'}` |")

        def body(p):   # 진행·속도·시간 줄을 뺀 출력 = 지표 전부
            return [ln for ln in read(p).splitlines() if not re.search(r'경과|ETA|dec/s|UserWarning|z = lambda', ln)]
        P('')
        for x, y in (('E256a', 'E256b'), ('E256a', 'E1024'), ('E256a', 'E4096')):
            if x in main and y in main:
                bx, by = body(main[x]), body(main[y])
                diff = sum(1 for p, q in zip(bx, by) if p != q) + abs(len(bx) - len(by))
                P(f'- {x} vs {y}: 출력 {len(bx)}줄 중 다른 줄 {diff}개 → ' + ('**글자까지 같음**' if diff == 0 else '다름'))
    P('')
    # B3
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
    # GPU
    g = os.path.join(o, 'gpu.csv')
    if os.path.exists(g) and ph:
        P('### A3. nvidia-smi (0.5 s) 구간별\n')
        rows = []
        for r in csv.reader(open(g, encoding='utf-8', errors='replace')):
            try:
                rows.append((dt.datetime.strptime(r[0].strip(), '%Y/%m/%d %H:%M:%S.%f'), float(r[1]), float(r[3]), float(r[4])))
            except Exception:
                pass
        mk = [(dt.datetime.strptime(' '.join(l.split()[:2]), '%Y/%m/%d %H:%M:%S.%f'), ' '.join(l.split()[2:]))
              for l in ph.splitlines() if l.strip()]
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
