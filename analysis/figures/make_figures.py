#!/usr/bin/env python3
"""analysis/figures 의 그림 두 장을 results/ 에 있는 값으로 다시 그림 (학습·평가 없음).

  curves.png  — 시드별 고정 장면 epReward 곡선 (results/<시드>/<p>_curve.csv)
  metrics.png — 24M 평균 행동 off vs comm (results/<시드>/_fig1_mean.md, 이진 COLREGs 는 lrmb_*.txt)

사용: python -X utf8 make_figures.py
"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results'
SEEDS = [(43, 'seed43_qr', 'qr'), (44, 'seed44_qr2', 'qr2'), (45, 'seed45_qr3', 'qr3')]
COL = {'off': '#257de0', 'comm': '#f47230'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'

_have = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((f for f in ('Malgun Gothic', 'AppleGothic', 'NanumGothic') if f in _have), 'DejaVu Sans')
plt.rcParams.update({
    'font.family': KFONT,
    'axes.unicode_minus': False, 'font.size': 10,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
})


def curves():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (seed, d, p) in zip(axes, SEEDS):
        pts = {'off': [], 'comm': []}
        with open(RES / d / f'{p}_curve.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                pts[r['arm']].append((float(r['decisions_M']), float(r['epReward'])))
        for arm in ('off', 'comm'):
            xs, ys = zip(*sorted(pts[arm]))
            ax.plot(xs, ys, '-o', color=COL[arm], lw=2, ms=4, label=arm, zorder=3)
            ax.annotate(f'{ys[-1]:.0f}', (xs[-1], ys[-1]), xytext=(4, 0), textcoords='offset points',
                        va='center', fontsize=9, color=INK)
        for x, t in ((9.04, '갈래 시작'), (16.06, '16M')):
            ax.axvline(x, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
            ax.text(x, 1.0, t, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=8.5, color=INK2)
        ax.set_title(f'시드 {seed}', color=INK, pad=16)
        ax.set_xlabel('학습량 (결정 수, M)')
        ax.set_xlim(0, 27)
    axes[0].set_ylabel('epReward (고정 장면)')
    axes[0].legend(frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(HERE / 'curves.png', dpi=150)


ROWS = [('배끼리 충돌 %', '배끼리 충돌 % (↓ 좋음)'), ('도착 %', '도착 % (↑)'),
        ('DCPA(통과거리) m', 'DCPA 통과거리 m (↑)'), ('COLREGs(Woerner) %', 'Woerner COLREGs % (↑)')]


def mean_table(d):
    vals = {}
    for line in (RES / d / '_fig1_mean.md').read_text(encoding='utf-8').splitlines():
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) > 3 and c[0] in dict(ROWS) and c[0] not in vals:
            vals[c[0]] = (float(c[1].split()[0]), float(c[2].split()[0]))
    return vals


def binary(d, p, seed):
    out = []
    for arm in ('off', 'comm'):
        t = (RES / d / f'lrmb_{p}_{arm}_s{seed}.txt').read_text(encoding='utf-8')
        out.append(float(re.search(r'\[binary-COLREGs\] rate=\s*([\d.]+)%', t).group(1)))
    return tuple(out)


def metrics():
    data = {k: [] for k, _ in ROWS}
    data['이진'] = []
    for seed, d, p in SEEDS:
        m = mean_table(d)
        for k, _ in ROWS:
            data[k].append(m[k])
        data['이진'].append(binary(d, p, seed))
    panels = ROWS + [('이진', '이진 COLREGs % (↑)')]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6))
    for ax, (k, title) in zip(axes, panels):
        for i, (off, comm) in enumerate(data[k]):
            ax.plot([i, i], [off, comm], color='#bdbdbd', lw=2, zorder=1)
            for arm, v in (('off', off), ('comm', comm)):
                ax.scatter(i, v, s=55, color=COL[arm], edgecolor='white', linewidth=2, zorder=3,
                           label=arm if i == 0 else None)
        ax.set_xticks(range(3), [str(s) for s, _, _ in SEEDS])
        ax.set_xlim(-0.6, 2.6)
        ax.set_xlabel('시드')
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis='x', visible=False)
        if k in ('COLREGs(Woerner) %', '이진'):
            ax.set_ylim(58, 72)          # 두 COLREGs 칸은 같은 눈금 — 차이 크기를 그대로 비교
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(HERE / 'metrics.png', dpi=150)


if __name__ == '__main__':
    curves()
    metrics()
    print('curves.png, metrics.png')
