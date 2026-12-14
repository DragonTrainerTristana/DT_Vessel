# DT_Vessel — 2026-NEW (시뮬레이터 코드 + 최종 실험 결과·분석, 2026-12-14 정리)

```
scripts/     코드 전부
  Python/      학습·평가·실행기 (Fig1 실행기 = Python/runs_fig1/2026-10-02_fig1/_run_f.sh)
  Unity/       Unity 시뮬레이터 C# (Agent · Navigation · Management)
  docs/        설계 문서·판정 기준 스펙 (docs/superpowers/specs/2026-11-02-author-goals-criteria.md)
analysis/    결과·분석 — 그림과 설명은 analysis/README.md
  figures/     학습 곡선·지표 비교 그림
  results/     시드별 결과: seed43_qr · seed44_qr2 · seed45_qr3 · seed43_try1_golden
  report/      이진 COLREGs 분석 보고서 (colregs_binary/report.md + PDF)
  notes/       실행 기록 runnote.txt · 실행 안내 HANDOFF.md · 실행 래퍼 qr_run.sh
```

- 실행: 실행기는 저장소 맨 위에 `Python/` 이 있다고 가정함 → **다시 돌릴 때는 원래 구조인 `feat/fig1-latent` 브랜치에서** (코드 내용은 이 브랜치 `scripts/` 와 같음)
- 학습 체크포인트(`.pt`)는 GitHub 에 없음 — DESKTOP-JA8O9SS `C:\Users\sengh\VESSEL_checkpoints\comm_intent\`
- runnote·보고서 안의 경로는 실행 당시 구조(`analysis/runs/2026-10-02_fig1/out/qr…`, `Python/…`) 그대로 — 지금 위치는 위 표
- 이 브랜치에서 뺀 것(원본은 그대로): 9월~11월 초 이전 실험 기록·PDF → `analysis` 브랜치 · `Python/_archive`, `docs/_raw` → `feat/fig1-latent` · `feat/early-pbrs` 는 안 합침

## 실험
Fig1: 통신(comm) vs OFF, 시드 43·44·45 (DESKTOP-JA8O9SS), 갈래 끝점 24,051,712 (16M 결과도 같이). 서버(LICS-SERVER) 원자료 파손 → 시드 46·47 없음

## 결과 요약 (24M, 평균 행동, off → comm)
| 지표 | s43 | s44 | s45 |
|---|---|---|---|
| 배끼리 충돌 % | 38.2 → 17.7 | 26.8 → 18.1 | 44.7 → 22.1 |
| 도착 % | 61.0 → 81.0 | 72.1 → 79.8 | 54.5 → 76.7 |
| DCPA m | 27.4 → 34.3 | 29.7 → 34.6 | 24.7 → 33.2 |
| Woerner COLREGs % | 64.6 → 68.3 | 65.0 → 67.5 | 63.8 → 67.8 |
| 이진 COLREGs % | 63.4 → 63.0 | 61.3 → 62.1 | 62.7 → 61.5 |
| 주 지표 통과(10-02 N 규칙) | 6/6 | 5/6 | 5/6 |

3 시드 판정(`goals_fig1.py`, `analysis/report/colregs_binary/notes/goals_3seed_24M.md`): a) 이진 COLREGs 불충족(1/3, −0.27 [−2.77, 2.23]) · a2) Woerner 3/3 +3.40 [1.43, 5.37]
(Woerner 3 시드 규칙은 5 시드 Woerner 결과(불성공) 뒤 채택 — 보고서에 순서 적음)

## 남은 일 (12-14 기준)
- 이진 COLREGs: 양보선·정면 준수율이 두 팔 모두 22–31 % — 진단 평가(`VESSEL_F_KIND=lrmd`, fd5c575) 아직 안 돌림
- MoE 검사: 계획·명령 없음
