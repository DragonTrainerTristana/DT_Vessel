#!/usr/bin/env python
"""train_vs_curve.py — 학습 로그 곡선(<run>_ep.csv) vs 고정 장면 곡선 점(curve_*.txt), qr·qr2·qr3 (2026-12-18, 저자 요청 1번).

  python train_vs_curve.py [win_M=1.0]   → train_vs_curve.md (stdout) + train_vs_curve.png
학습 로그 값 at x = ep.csv 의 step ∈ (x − win, x] 행을 n_ep 가중 평균(그 update 안에 끝난 에피소드). 곡선 점 = eval_ckpt 고정 장면
(평가 시드 999, 256 env, burn-in 2400 + 3000 + drain 3000, 표본 행동). M 판정 = curve_fig1.m_check 그대로.
가벼움(텍스트 파싱 + matplotlib) → Mac.
"""
import csv, glob, math, os, re, statistics as stt, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.normpath(os.path.join(HERE, '..', '2026-10-02_fig1', 'out'))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', '_dev_dyn', 'Python', 'runs_fig1', '2026-10-02_fig1')))
from curve_fig1 import m_check  # noqa: E402  (곡선 M 판정 정의 그대로)

WIN = float(sys.argv[1]) * 1e6 if len(sys.argv) > 1 else 1e6
RUNS = (('qr', 43), ('qr2', 44), ('qr3', 45))
BRANCH = 9043968
FIVE = (9.04397, 12.0, 16.0, 20.0, 24.0)          # 제안: 갈래점(trunk 끝) + 갈래 4점
METRICS = (('epReward', 'ep_return_mean', 'epReward'), ('goal', 'goal', '도착 %'), ('vColl', 'vColl', '선박 충돌 %'))
P = print


def ep_rows(path):
    with open(path, encoding='utf-8') as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def curve_pts(run, arm, seed):
    out = {}
    for name in ([f'trunk_d6_s{seed}'] + ([f'{arm}_s{seed}'] if arm else [])):
        for f in glob.glob(os.path.join(FIG, run, f'curve_{run}_{name}_*M.txt')):
            x = float(re.search(r'_([0-9.]+)M\.txt$', f).group(1))
            if x in (16.0563, 24.0517):                  # 끝 모델 = step16M·step24M 과 같은 모델(출력 글자까지 같음) → 한 번만
                continue
            s = open(f, encoding='utf-8', errors='replace').read()
            v = {k: float(m.group(1)) for k, rx in (('epReward', r'epReward=\s*(-?[0-9.]+)'), ('goal', r'goal=\s*([0-9.]+)%'),
                                                     ('vColl', r'vColl=\s*([0-9.]+)%'))
                 for m in [re.search(rx, s)] if m}
            if len(v) == 3:
                out[x] = v
    return dict(sorted(out.items()))


def train_at(rows, x, col):
    lo, hi = x * 1e6 - WIN, x * 1e6 + 1
    sel = [r for r in rows if lo < r['step'] <= hi and r['n_ep'] > 0]
    n = sum(r['n_ep'] for r in sel)
    return sum(r[col] * r['n_ep'] for r in sel) / n if n else None, n


def rolling(rows, col):
    xs, ys = [], []
    for i, r in enumerate(rows):
        sel = [q for q in rows[max(0, i - 40):i + 1] if r['step'] - WIN < q['step'] <= r['step'] and q['n_ep'] > 0]
        n = sum(q['n_ep'] for q in sel)
        if n:
            xs.append(r['step'] / 1e6)
            ys.append(sum(q[col] * q['n_ep'] for q in sel) / n)
    return xs, ys


def corr(a, b):
    ma, mb = stt.mean(a), stt.mean(b)
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb) if va and vb else float('nan')


def main():
    data = {}
    for run, seed in RUNS:
        tr = ep_rows(os.path.join(FIG, run, f'{run}_trunk_d6_s{seed}_ep.csv'))
        for arm in ('off', 'comm'):
            br = [r for r in ep_rows(os.path.join(FIG, run, f'{run}_{arm}_s{seed}_ep.csv')) if r['step'] > BRANCH]
            data[(seed, arm)] = ([r for r in tr if r['step'] <= BRANCH] + br, curve_pts(run, arm, seed))
    P(f'# 학습 로그 곡선 vs 고정 장면 곡선 (qr·qr2·qr3, 학습 로그 창 = 체크포인트 앞 {WIN / 1e6:g}M 결정)\n')
    P('- 학습 로그 = `<run>_ep.csv`(update 마다 그 update 안에 끝난 에피소드 평균, 표본 행동 + 학습 중 정책). 곡선 = 고정 장면 평가(평가 시드 999)')
    P('- 끝 모델 점 16.0563M·24.0517M 은 step16M·step24M 과 같은 모델이라 뺌 → 팔마다 13점(trunk 5 + 갈래 8)')
    P(f'- 창 안 에피소드 수(중앙): {int(stt.median([train_at(rows, x, "goal")[1] for rows, pts in data.values() for x in pts]))}개\n')
    P('## 1. 점마다 차이 (학습 로그 − 곡선)\n')
    P('| 지표 | 팔 | 점 | 평균 차 | 평균 |차| | 최대 |차| | 상관(점 사이) |\n|---|---|---|---|---|---|---|')
    for k, col, lab in METRICS:
        for arm in ('off', 'comm'):
            d, a, b = [], [], []
            for seed in (43, 44, 45):
                rows, pts = data[(seed, arm)]
                for x, v in pts.items():
                    t = train_at(rows, x, col)[0]
                    if t is not None:
                        d.append(t - v[k]); a.append(t); b.append(v[k])
            P(f'| {lab} | {arm} | {len(d)} | {stt.mean(d):+.1f} | {stt.mean(map(abs, d)):.1f} | {max(map(abs, d)):.1f} | {corr(a, b):.2f} |')
    P('\n## 2. 곡선 M 판정 (curve_fig1.m_check, epReward) — 같은 x 에서 고정 장면 13점 · 학습 로그 13점 · 고정 장면 5점\n')
    P(f'- 5점 = {", ".join(f"{x:g}M" for x in FIVE)} (갈래점 = trunk 끝, 두 팔 공통)\n')
    P('| 시드 | 팔 | 고정 13점: 첫·최고·끝·최대 하락 → M | 학습 로그 13점 → M | 고정 5점 → M |\n|---|---|---|---|---|')
    for seed in (43, 44, 45):
        for arm in ('off', 'comm'):
            rows, pts = data[(seed, arm)]
            c = [v['epReward'] for v in pts.values()]
            t = [train_at(rows, x, 'ep_return_mean')[0] for x in pts]
            f5 = [pts[x]['epReward'] for x in FIVE if x in pts]

            def fm(s):
                dr, ok = m_check(s)
                return f"{s[0]:.0f}·{max(s):.0f}·{s[-1]:.0f}·{dr:.0f} → {'우상향' if ok else '불통과'}"
            P(f'| {seed} | {arm} | {fm(c)} | {fm(t)} | {fm(f5) if len(f5) == 5 else "점 부족"} |')
    P('\n## 3. 갈래 뒤 comm − off 부호 (같은 x 에서) — 학습 로그와 고정 장면이 같은 쪽을 가리키나\n')
    P('| 지표 | 시드 | x(M) | 고정 장면 comm−off | 학습 로그 comm−off | 같은 부호 |\n|---|---|---|---|---|---|')
    agree = {}
    for k, col, lab in METRICS:
        for seed in (43, 44, 45):
            po, pc = data[(seed, 'off')][1], data[(seed, 'comm')][1]
            for x in [x for x in po if x > 9.1 and x in pc]:
                fc = pc[x][k] - po[x][k]
                tc = train_at(data[(seed, 'comm')][0], x, col)[0] - train_at(data[(seed, 'off')][0], x, col)[0]
                same = (fc > 0) == (tc > 0)
                agree.setdefault(lab, []).append(same)
                if k == 'epReward':
                    P(f'| {lab} | {seed} | {x:g} | {fc:+.1f} | {tc:+.1f} | {"예" if same else "★아니오"} |')
    P('\n- 부호 일치(갈래 8점 × 시드 3): ' + ' · '.join(f'{lab} {sum(v)}/{len(v)}' for lab, v in agree.items()))
    # 그림
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['AppleGothic', 'Malgun Gothic', 'NanumGothic', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    col_arm = {'off': '#3b7dd8', 'comm': '#e8743b'}
    fig, axs = plt.subplots(3, 3, figsize=(15, 10.5), sharex=True)
    for j, (seed) in enumerate((43, 44, 45)):
        for i, (k, col, lab) in enumerate(METRICS):
            ax = axs[i, j]
            for arm in ('off', 'comm'):
                rows, pts = data[(seed, arm)]
                xs, ys = rolling(rows, col)
                ax.plot(xs, ys, color=col_arm[arm], lw=1.2, alpha=0.55, label=f'{arm} 학습 로그 ({WIN / 1e6:g}M 창)')
                px = list(pts)
                ax.plot(px, [pts[x][k] for x in px], 'o', ms=6, color=col_arm[arm], mec='white', mew=1.2,
                        label=f'{arm} 고정 장면 점')
                f5 = [x for x in FIVE if x in pts]
                ax.plot(f5, [pts[x][k] for x in f5], 'o', ms=12, mfc='none', mec='#222', mew=1.0,
                        label='제안 5점' if arm == 'off' else None)
            ax.axvline(BRANCH / 1e6, color='#999', ls=':', lw=1)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(f'시드 {seed}')
            if j == 0:
                ax.set_ylabel(lab)
            if i == 2:
                ax.set_xlabel('학습량 (결정 수, M)')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False)
    fig.suptitle('학습 로그 곡선 vs 고정 장면 곡선 (qr·qr2·qr3)', fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(os.path.join(HERE, 'train_vs_curve.png'), dpi=110)


if __name__ == '__main__':
    main()
