# 결과 정리 — 통신(comm) vs 통신 없음(off), 시드 43·44·45

같은 trunk(공용 사전학습)에서 출발해 9.04M 결정에서 두 갈래로 나눈 뒤, 한쪽은 통신을 켜고(comm) 한쪽은 끈 채로(off) 24M까지 학습했습니다. 시드는 43·44·45 세 개이고 모두 DESKTOP-JA8O9SS 에서 돌렸습니다. 판정 기준은 `scripts/docs/superpowers/specs/2026-11-02-author-goals-criteria.md` 에 결과 보기 전에 적어 둔 것을 그대로 씁니다.

## 그림 1. 학습 곡선

![학습 곡선](figures/curves.png)

체크포인트마다 같은 고정 장면 세트로 평가한 epReward 입니다. 9.04M(갈래 시작)까지는 같은 trunk 라 두 선이 겹치고, 그 뒤로 comm 이 세 시드 모두 위로 벌어집니다. 16M 은 원래 갈래 끝점이었고, 11-02 에 24M 으로 늘렸습니다.

- 원본 그림: `results/seed43_qr/qr_curve.pdf` · `results/seed44_qr2/qr2_curve.pdf` · `results/seed45_qr3/qr3_curve.pdf` (실행기가 만든 것)
- 그린 값: 같은 폴더의 `<p>_curve.csv`, 체크포인트별 평가 출력은 `curve_<p>_<팔>_s<시드>_<M>.txt`

## 그림 2. 24M 끝 모델 비교

![24M 지표 비교](figures/metrics.png)

24M 끝 모델을 평균 행동(tanh(mean))으로 평가한 값입니다. 점 하나가 한 시드의 한 팔이고, 회색 선이 같은 시드의 off–comm 짝입니다.

충돌·도착·통과거리는 세 시드 모두 comm 쪽으로 크게 움직입니다. COLREGs 는 지표에 따라 갈립니다. Woerner 점수는 세 시드 모두 comm 이 3–4 %p 높은데, 조우 하나하나를 지켰다/안 지켰다로 세는 이진 준수율은 ±1 %p 안에서 시드마다 방향이 다릅니다. 두 COLREGs 칸은 일부러 같은 눈금(58–72 %)으로 그렸습니다.

| 지표 (off → comm) | 시드 43 | 시드 44 | 시드 45 |
|---|---|---|---|
| 배끼리 충돌 % | 38.2 → 17.7 | 26.8 → 18.1 | 44.7 → 22.1 |
| 도착 % | 61.0 → 81.0 | 72.1 → 79.8 | 54.5 → 76.7 |
| DCPA 통과거리 m | 27.4 → 34.3 | 29.7 → 34.6 | 24.7 → 33.2 |
| Woerner COLREGs % | 64.6 → 68.3 | 65.0 → 67.5 | 63.8 → 67.8 |
| 이진 COLREGs % | 63.4 → 63.0 | 61.3 → 62.1 | 62.7 → 61.5 |

- 값의 출처: 위 네 줄은 `results/<시드>/_fig1_mean.md`, 이진 COLREGs 는 `results/<시드>/lrmb_*.txt` 의 `[binary-COLREGs]` 줄
- 같은 표의 16M 값: `_fig1_mean_16M.md` · 표본 행동으로 평가한 표: `_fig1.md`, `_fig1_16M.md`

## 판정

시드 3개 중간 판정(스펙 §10, `goals_fig1.py --interim 3`)은 `report/colregs_binary/notes/goals_3seed_24M.md` 에 있습니다.

- 이진 COLREGs(주 지표 a): 불충족 — comm 승 1/3, 차 −0.27 %p [95 % CI −2.77, 2.23]
- Woerner(a2): 3/3, +3.40 %p [1.43, 5.37]. 다만 이 3 시드 규칙은 5 시드 Woerner 판정(불성공, +2.34 [−0.36, 5.04])을 본 뒤에 정한 것이라 그 순서를 같이 적어야 합니다.

왜 두 COLREGs 지표가 갈리는지는 `report/colregs_binary/report.md` (PDF: `report/2026-11-05_COLREGs_이진준수율_분석.pdf`)에 정리돼 있습니다. 요약하면 Woerner 는 통과거리(S)·변침 시점(D)·변침 크기(A)에 방향과 상관없이 부분 점수를 주는데 comm 은 이 성분들이 오르고, 방향 성분(T·C)은 오히려 낮습니다. 방향만 보는 이진 준수율이 그대로인 이유입니다. 양보선·정면 조우의 이진 준수율은 두 팔 모두 22–31 % 수준입니다.

## 폴더

```
figures/   그림 1·2 (PNG) + make_figures.py
results/   seed43_qr · seed44_qr2 · seed45_qr3 — 시드별 결과 전부
           seed43_try1_golden — 시드 43 첫 시도 (골든 검사 불통과로 학습 전에 멈춤, 기록만)
report/    이진 COLREGs 분석 보고서
notes/     runnote.txt (실행 기록), HANDOFF.md (실행 안내), qr_run.sh (실행 래퍼)
```

시드 폴더 안에서 자주 보는 파일:

| 파일 | 내용 |
|---|---|
| `_fig1_mean.md` | 24M 평균 행동 판정표 (그림 2 의 값) |
| `<p>_curve.pdf` · `<p>_curve.csv` | 학습 곡선 (그림 1 의 값) |
| `lrmb_*.txt` | 이진 COLREGs 재평가 |
| `meaneval/_meaneval_<p>.md` | trunk 체크포인트 재평가 (표본 vs 평균 행동) |
| `_timeline.txt` | 단계별 시작·끝 시각 |
| `<p>_<팔>_s<시드>.csv`, `*_ep.csv`, `*_aux.csv` | 학습 중 기록 (`.16M` 은 24M 연장 전 사본) |

그림은 `figures/` 에서 `python -X utf8 make_figures.py` 로 다시 그릴 수 있습니다(results/ 의 값만 읽음). runnote 와 보고서 안의 경로는 실행 당시 구조(`analysis/runs/2026-10-02_fig1/out/qr…`)로 적혀 있는데, 지금은 각각 `results/seed43_qr` 등으로 옮겨져 있습니다.
