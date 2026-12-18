#!/usr/bin/env python
"""eplog_bias.py <eplog.csv> <burnin> <eval_decisions> [label] — (1) burn-in 안정화(시작 구간별 결과 비율) (2) 창 길이 W·drain 상한 D 별로 '평가가 세는 에피소드'를 그대로 흉내 내
결과 비율이 얼마나 치우치는지 (2026-12-18, 저자 요청 2번). 표준 라이브러리만.

세는 규칙 = eval_ckpt 그대로: 배마다 burn-in 뒤 첫 종료 에피소드는 뺌(counted 게이트) · 창 [burnin, burnin+W) 안에서 끝난 것
+ drain D 면 창 끝에 진행 중이던 에피소드가 burnin+W+D 전에 끝나면 넣음. 같은 실행의 앞부분이라 W 가 짧은 실행과 장면이 같음.
W 는 실제 평가 창(eval_decisions) 이하만 — 그 실행이 drain 으로 끝까지 마감한 범위. 기준 = W = 평가 창 + drain 끝까지.
"""
import csv, math, sys
from collections import defaultdict

OUT = {1: 'goal', 2: 'vColl', 3: 'oColl', 4: 'TO'}


def load(path):
    with open(path, encoding='utf-8') as f:
        return [tuple(int(v) for v in (r['agent'], r['start'], r['end'], r['outcome'])) for r in csv.DictReader(f)]


def counted(rows, burnin):
    """eval_ckpt counted 게이트: 배마다 end >= burnin 인 첫 에피소드 제외."""
    by = defaultdict(list)
    for a, s, e, o in rows:
        if e >= burnin:
            by[a].append((e, s, o))
    out = []
    for a, eps in by.items():
        eps.sort()
        out += [(s, e, o) for e, s, o in eps[1:]]
    return out


def rates(eps):
    n = len(eps)
    c = defaultdict(int)
    for _, _, o in eps:
        c[o] += 1
    return n, {k: 100 * c[o] / n if n else float('nan') for o, k in OUT.items()}


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.ceil(p * len(xs))) - 1)] if xs else None


def report(path, burnin, window, label='', P=print):
    rows = load(path)
    eps = counted(rows, burnin)
    last = max(e for _, _, e, _ in rows)
    P(f'\n#### {label or path}: 에피소드 {len(rows)}개 기록(세는 대상 {len(eps)}개), 마지막 step {last}, burn-in {burnin}\n')
    full = [r for r in rows if 0 <= r[1] < burnin + window]   # 창 안 시작 = drain 으로 전부 끝남
    P('- 에피소드 길이(결정) 분위 — 시작이 burn-in 뒤 ~ 창 끝 전이라 끝까지 기록된 에피소드:\n')
    P('| 결과 | n | 평균 | p50 | p90 | p99 | p99.9 | 최대 |\n|---|---|---|---|---|---|---|---|')
    groups = [('전체', [e - s + 1 for _, s, e, _ in full])] + \
             [(k, [e - s + 1 for _, s, e, o in full if o == oc]) for oc, k in OUT.items()]
    for k, L in groups:
        if L:
            P(f'| {k} | {len(L)} | {sum(L) / len(L):.0f} | {q(L, .5)} | {q(L, .9)} | {q(L, .99)} | {q(L, .999)} | {max(L)} |')
    # 기준: 가장 긴 W(마지막 종료가 drain 안에 끝나게) — 창 안 시작 에피소드 전부
    Ws = sorted({w for w in (2500, 5000, 10000) if w <= window} | {window})
    Wmax = window
    started = lambda W: [x for x in eps if x[0] < burnin + W]  # noqa: E731
    ref_n, ref = rates(started(Wmax))
    P(f'\n- 기준 = W {Wmax} · drain 끝까지(창 안 시작 {ref_n}개): ' + ' · '.join(f'{k} {v:.2f} %' for k, v in ref.items()))
    P('- 표 = 그 규칙으로 센 비율 − 기준 (pt). 잘림 = 창 안에서 시작했는데 안 센 비율. 이항 SE = 기준 n 으로 본 참고값(독립 가정, 하한)\n')
    P('| W | drain D | 센 n | 잘림 % | goal | vColl | oColl | TO | 평균 길이 |\n|---|---|---|---|---|---|---|---|---|')
    for W in Ws:
        st = started(W)
        for D in (0, 1000, 2000, 3000, 4500, None):
            cut = burnin + W - 1 + (D if D is not None else 10 ** 9)
            got = [x for x in st if x[1] <= cut]
            n, r = rates(got)
            ml = sum(e - s + 1 for s, e, _ in got) / n if n else float('nan')
            P(f"| {W} | {'끝까지' if D is None else D} | {n} | {100 * (1 - n / len(st)):.1f} | "
              + ' | '.join(f'{r[k] - ref[k]:+.2f}' for k in OUT.values()) + f' | {ml:.0f} |')
    se = {k: 100 * math.sqrt(ref[k] / 100 * (1 - ref[k] / 100) / ref_n) for k in OUT.values()}
    P('\n- 기준 이항 SE(pt): ' + ' · '.join(f'{k} {v:.2f}' for k, v in se.items()))
    for W in Ws:
        rem = sorted(x[1] - (burnin + W - 1) for x in started(W) if x[1] > burnin + W - 1)
        if rem:
            P(f'- W {W}: 창 끝 진행 중 {len(rem)}개를 다 끝내는 데 필요한 drain — 99 % {q(rem, .99)} · 99.9 % {q(rem, .999)} · 전부 {rem[-1]}')


def stability(path, label='', binw=300, ref_from=2400, P=print):
    """burn-in 안정화: 시작 step 구간별 결과 비율(재스폰한 에피소드만, 다 끝난 구간만 = 시작 ≤ 마지막 step − 4500).
    기준 = 시작 ≥ ref_from 인 에피소드 전부. 차이 / 이항 SE 를 같이 적음(독립 가정, 하한)."""
    rows = [r for r in load(path) if r[1] >= 0]
    last = max(e for _, _, e, _ in load(path))
    done_to = last - 4500
    ref = [(s, e, o) for _, s, e, o in rows if ref_from <= s <= done_to]
    if not ref:
        P(f'\n#### {label}: 안정화 표 못 냄(다 끝난 시작 구간이 {ref_from} 뒤에 없음)')
        return
    rn, rr = rates(ref)
    P(f'\n#### {label}: burn-in 안정화 — 시작 step {binw} 구간별 결과 비율 − 기준(시작 {ref_from}–{done_to}, n {rn}) (pt)\n')
    P('- 기준: ' + ' · '.join(f'{k} {v:.2f} %' for k, v in rr.items()) + '. 괄호 = 차 ÷ 그 구간 이항 SE\n')
    P('| 시작 구간 | n | goal | vColl | oColl | TO | 평균 길이 |\n|---|---|---|---|---|---|---|')
    for b0 in range(0, done_to + 1, binw):
        eps = [(s, e, o) for _, s, e, o in rows if b0 <= s < min(b0 + binw, done_to + 1)]
        if not eps:
            continue
        n, r = rates(eps)
        cells = []
        for k in OUT.values():
            p = rr[k] / 100
            se = 100 * math.sqrt(max(p * (1 - p), 1e-12) / n)
            cells.append(f'{r[k] - rr[k]:+.2f} ({(r[k] - rr[k]) / se:+.1f})')
        P(f'| {b0}–{b0 + binw - 1} | {n} | ' + ' | '.join(cells) + f' | {sum(e - s + 1 for s, e, _ in eps) / n:.0f} |')


if __name__ == '__main__':
    report(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else '')
    stability(sys.argv[1], sys.argv[4] if len(sys.argv) > 4 else '')
