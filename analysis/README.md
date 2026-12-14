# analysis — 최종 실험 결과·분석

시드 43·44·45, DESKTOP-JA8O9SS, 갈래 끝점 24M (16M 같이 보관). 판정 기준 = `scripts/docs/superpowers/specs/2026-11-02-author-goals-criteria.md`

## results/ — 시드별 결과
| 폴더 | 시드 |
|---|---|
| `seed43_qr/` | 43 |
| `seed44_qr2/` | 44 |
| `seed45_qr3/` | 45 |
| `seed43_try1_golden/` | 43 시도 1 (골든 비트동일 불통과 → 저자 면제, 학습 안 함) |

각 시드 폴더 안:
| 파일 | 내용 |
|---|---|
| `_fig1_mean.md` / `_fig1_mean_16M.md` | 평균 행동 판정표 24M / 16M |
| `_fig1.md` / `_fig1_16M.md` | 표본 행동 판정표 24M / 16M |
| `lrm_*` · `lr_*` (`lrm16_*` · `lr16_*`) | 위 표의 원 평가 출력 |
| `lrmb_*.txt` | 이진 COLREGs 재평가 (`[binary-COLREGs]` 줄; `_fig1_lrmb.md` 표에는 이진 줄 없음) |
| `meaneval/` | trunk 체크포인트 재평가 |
| `_timeline.txt` | 단계별 시각 |
| `*.csv` · `*.log` · `<p>_curve.pdf` | 학습 기록·곡선 |

## report/
- `colregs_binary/report.md` + `2026-11-05_COLREGs_이진준수율_분석.pdf` — 이진 COLREGs 분석
- `colregs_binary/notes/goals_3seed_24M.md` — 3 시드 판정표 · `decompose.py` — 수치 분해 (`python -X utf8 decompose.py`, 결과 = `decompose_out.txt`)

## notes/
- `runnote.txt` — 실행 기록 전체 (끊고 다시 띄운 일, 명령과 다르게 한 일 포함)
- `HANDOFF.md` — 실행 안내 · `qr_run.sh` — 이 기계 실행 래퍼 · `lrmb_desktop.log`
