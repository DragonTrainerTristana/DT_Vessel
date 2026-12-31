# analysis — 결과 분석 묶음 (2026-09-30 – 10-28)

브랜치 `analysis` 전용 폴더. 코드는 `feat/fig1-latent` 8d6bc88 그대로이고, 이 폴더만 더함.
10-13 q_ 배치는 `feat/fig1-latent` b6a4341, 10-27 R0 재평가는 071487b, 10-28 qd_ trunk 는 2cd2fbd 코드로 돎 — 그 코드 변경은 이 브랜치에 안 넣음(코드·스펙은 `feat/fig1-latent` 에서 볼 것).
새 분석은 날짜별로 이 폴더에 계속 추가함(PDF 는 `pdf/<날짜>_…`, 자료·생성기는 `runs/` 아래 원본 구조 그대로).
학습·평가 코드는 여기서 안 바꿈. 새 실험 없음 — 이미 돈 배치의 로그와 그것을 읽어 만든 보고서임.

> ★2026-11-05 저자 지시: LICS-SERVER(Windows 계정 `OSH`)에서 돈 10-01–11-04 실행 기록(로그·평가 출력·notes)을 이 브랜치에서 지움. 서버가 고장 나 그 기록을 쓰지 않고 Windows(DESKTOP-JA8O9SS)에서 다시 돌리기로 함. 남긴 것 = DESKTOP 기록(`qr`·`qr2`·`qr3`·`q1102_notes`·`qr_try1_golden`·f_ 흉내·smoke)·스크립트·보고서 PDF·해석 문서. PDF·해석 문서의 10월 수치는 근거 자료가 지워진 서버 실행값이라 새 판정에 쓰지 않음. 지운 파일은 git 히스토리(ff87ec2 이전)에 남음.

## 들어 있는 것

| 폴더 | 내용 |
|---|---|
| `pdf/` | 결과 보고서 PDF 31개 (09-30 – 11-05) |
| `runs/2026-09-30_t/` | 보상 v3 + 판정기 v2 배치 t_ — 로그·평가 출력·원인 분석(`rootcause_2026-09-30.md`)·보고서 조립 스크립트 |
| `runs/2026-10-01_scripted/` | 규칙 배 평가 1–4차 — 평가 출력·요약·보고서 생성기 |
| `runs/2026-10-02_imitation/` | 흉내 시작 P0 (i_) — 로그·판정 표 |
| `runs/2026-10-26_a2z/` | 10-26 A–Z 진단(읽기 전용 종합) — 보고서 원본 `report.md`·렌즈 6개 검증 결과 `findings_lenses.json`·판정식 MC `mc_pass_prob.py`·PDF 생성기 |
| `runs/2026-10-26_ref_port/` | 10-26 레퍼런스 포팅 — 논문·코드 원문에서 뽑은 설정과 검증 판정 `references_verified.json`·포팅 명세와 리뷰 `port_spec.json`·보고서 원본 `report.md`(Zotero 컬렉션 MNMHENXE) |
| `runs/2026-10-28_r0_interp/` | 10-28 R0 해석 — 잡음 격차·trunk 별 평균 행동 하락 모양(직진형·우회형·불안정)·통신 vs OFF 평균 행동, 표 생성기 `r0_interpret.py`(입력 = `runs/2026-10-02_fig1/out/meaneval_*`·`diag_trunk_n`) |
| `runs/2026-10-28_early_avoid/` | 10-28 미리 피하는 보상 A–Z(설계 분석, 학습 없음) — 시간 척도·조건 5·후보 7(A–G)·연속 위험 예고 PBRS 제안 |
| `runs/2026-10-29_qd_interp/` | 10-29 qd_ 해석 — 성공 기준 3/3·학습 곡선·PPO 계측·순위 관문 v5 불통과 내용((iii) 여유 부족 · (v) v4 와 같은 값) |
| `runs/2026-10-30_q29_interp/` | 10-30 병렬 3건 해석 — qd_ 통신 vs OFF(주 지표·평균 행동·저자 논리 세부 신호)·qe_ 예고 PBRS 불채택·qd2_ 재현·한계·다음 |
| `runs/2026-10-30_seed2_ablate_interp/` | 10-30 시드 2개 통신 vs OFF·메시지 절제 해석 — 시드별 승패·COLREGs 엇갈림(좌현 회피)·절제(far56·shuffle·state·decl0)·다음 |
| `runs/2026-10-30_paper_plan/` | 10-30 논문 최종 설계안(제안) — 논리 사슬·현 위치·COLREGs 원인과 R*·5 시드 설계·그림·리뷰어 질문·순서·대안 |
| `runs/2026-10-30_stage2_plan/` | 10-30 묘책 — 2단계 학습(검증된 trunk 재사용 → 두 팔 원거리 COLREGs 규칙 벌점 갈래), 2×2·헤지 배치·사전 기준 · **`HANDOFF.md` = 10-30 저녁 인계(c034422 실행 중 배치·결과 오면 할 분석 순서·안 만든 코드)** |
| `runs/2026-11-01_rootcause/` | 11-01 통신 결과 부진 원인·해결 방안(읽기 전용 종합, 새 학습·평가 없음) — 원인 8개 순위·방안 N1–N9·B1–B5·L1–L6·추천 경로·저자 결정 A0–A15 · 보고서 원본 `report.md` · 손계산·MC `notes/`(운동학 kin56·검정력 power·trunk 로그 파싱 등) |
| `runs/2026-11-02_goals_run/` | 11-02 저자 성공 지표(스펙 `2026-11-02-author-goals-criteria.md`, `feat/fig1-latent` 03c4179) 실행 인계 — **`HANDOFF.md` = 새 기계(DESKTOP-JA8O9SS) 인계, 11-02 서버 고장 개정**(시드 43–47 을 qr_…qr5_ 로 처음부터, 시드 43 먼저) |
| `runs/2026-11-05_colregs_binary/` | 11-05 COLREGs 이진 준수율 재평가 분석(시드 43–45, 24M, 평균 행동, 새 학습·평가 없음) — 사전등록 판정표(a 이진 불성공 1/3 · a2 Woerner 3/3) · 두 지표가 갈린 이유(역할 구성·Woerner 성분·충돌 몫) · 역할별 · 거리별 조율 · 측정 주의 · 보고서 원본 `report.md` · 분해 `notes/decompose.py`(입력 = `runs/2026-10-02_fig1/out/qr*/lrmb_*·lrm_*·lrm16_*`) · 숫자 대조 `notes/numcheck.py` · 판정표 `notes/goals_3seed_24M.md` |
| `runs/2026-10-02_fig1/` | Fig1 배치 f_ · f2_ · n_ · q_(qa_ · qb_) · R0 무학습 재평가(10-27) · qd_ trunk(10-28) — `out/`(배치 로그·관문 기록·진단 출력), `report/`(보고서 생성기·진단 스크립트) |
| `runs/2026-12-18_speed/` · `runs/2026-12-28_speed_plan/` · `runs/2026-12-31_speed_check/` | 12월 속도 측정·종류별 방안·짧은 시간 재기와 `VESSEL_FAST` 검사 |
| `runs/2026-12-31_unity_link/` | 12-31 학습한 배를 Unity 에서 돌릴 수 있나 — 연결 방식 시험(대역 = Python 시뮬레이터), Unity 가 학습 설정과 다른 곳 7개, 순서 제안. 7절 = Unity 3파일 수정·새 실행 파일 검사(Mac, 13개 항목 통과) |

원본 위치 = Dropbox `Private_Paper_Project/0702_NewVessel/runs/` (폴더 구조 그대로 옮김).
체크포인트(`.pt`)는 안 넣음.

## PDF ↔ 생성기

| PDF (`pdf/`) | 생성기 (`runs/` 아래) |
|---|---|
| 2026-09-30_보상v3_t배치결과 | `2026-09-30_t/build_t_report.py` (+ `t_report_data.py` · `report_parse.py`) |
| 2026-10-01_통신_COLREGs_쉬운설명 | `2026-09-30_t/easy_report/build.py` · `make_figs.py` |
| 2026-10-01_규칙배_평가결과 | `2026-10-01_scripted/report/make_report.py` |
| 2026-10-02_규칙배2차_COLREGs규칙배_결과 | `2026-10-01_scripted/report/make_report2.py` |
| 2026-10-02_Woerner재채점_흉내P0_결과 | `2026-10-01_scripted/report/make_report3.py` |
| 2026-10-02_규칙배4차_Fig1상한_결과 | `2026-10-01_scripted/report/make_report4.py` |
| 2026-10-03_Fig1_f2_흉내P0_결과 | `2026-10-02_fig1/report/make_report_p0.py` |
| 2026-10-03_지시별_결과_종합 | `2026-10-02_fig1/report/make_report_all.py` |
| 2026-10-06_Fig1_f2_통신vsOFF_결과 | `2026-10-02_fig1/report/make_report_fig1.py` |
| 2026-10-06_f2_학습곡선 | `2026-10-02_fig1/report/diag/curve_train.py` |
| 2026-10-07_정면조우_원인진단 | `2026-10-02_fig1/report/make_report_headon.py` (측정 `report/diag/headon/`) |
| 2026-10-07_무통신_보상하락_진단 | `2026-10-02_fig1/report/make_report_offdrop.py` (측정 `report/diag/offdrop/eval_any.py`) |
| 2026-10-07_n배치_순위관문v4_결과 | `2026-10-02_fig1/report/make_report_rank_n.py` (자료 `out/_rank_v4.json` · `out/diag_rank/`) |
| 2026-10-09_n배치_trunk관문_결과 | `2026-10-02_fig1/report/make_report_trunk_n.py` (자료 `out/n_trunk_d6_s43.*` · `out/_gate.log`) |
| 2026-10-13_q배치_단계1_trunk갈림길_결과 | `2026-10-02_fig1/report/make_report_trunk_q.py` (자료 `out/qa/` · `out/qb/` · `out/diag_trunk_n/` · `out/q_stage1_notes/`) |
| 2026-10-13_q배치_qb_phase1_통신vsOFF_결과 | `2026-10-02_fig1/report/make_report_fig1_qb.py` (자료 `out/qb/` · `out/q_stage1_notes/runnote_phase1.txt`) |
| 2026-10-26_A2Z_진단_할일 | `2026-10-26_a2z/make_pdf.sh report.md <출력.pdf>` (Mac: pandoc + Chrome headless; 자료 `findings_lenses.json` · Dropbox `runs/` 로그) |
| 2026-10-26_레퍼런스_포팅 | `2026-10-26_ref_port/make_pdf.sh report.md <출력.pdf>` (자료 `references_verified.json` · `port_spec.json`) |
| 2026-10-27_R0_무학습재평가_표본vs평균행동_결과 | `2026-10-02_fig1/report/make_report_r0.py` (자료 `out/meaneval_qb/` · `out/meaneval_qa/` · `out/diag_trunk_n/` · `out/qb/curve_qb_*.txt` · `out/r0_notes/`) |
| 2026-10-28_R0_해석_다음단계 | `2026-10-28_r0_interp/make_pdf.sh report.md <출력.pdf>` (표 = `python3 r0_interpret.py runs/2026-10-02_fig1/out`) |
| 2026-10-28_미리피하기_보상_AtoZ | `2026-10-28_early_avoid/make_pdf.sh report.md <출력.pdf>` (설계 문서, 자료 = 코드·스펙 인용) |
| 2026-10-28_qd_trunk_위험56m_떨림수정_결과 | `2026-10-02_fig1/report/make_report_qd.py <출력 폴더>` (자료 `out/qd/` · `out/meaneval_qd/` · `out/qd_notes/` · 비교 `out/n_trunk_d6_s43.log` · `out/diag_trunk_n/` · `out/qa/` · `out/qb/` · `out/meaneval_qa/` · `out/meaneval_qb/`) |
| 2026-10-29_qd_해석_순위관문 | `2026-10-29_qd_interp/make_pdf.sh report.md <출력.pdf>` (자료 = `runs/2026-10-02_fig1/out/qd/`·`meaneval_qd/`) |
| 2026-10-29_병렬3건_qd갈래_qe_qd2_결과 | `2026-10-02_fig1/report/make_report_q29.py <출력 폴더>` (자료 `out/qd/` · `out/qe/` · `out/qd2/` · `out/meaneval_qd/` · `out/meaneval_qe/` · `out/meaneval_qd2/` · `out/q29_notes/`) |
| 2026-10-30_병렬3건_해석_다음단계 | `2026-10-30_q29_interp/make_pdf.sh report.md <출력.pdf>` (자료 = `runs/2026-10-02_fig1/out/qd/`·`meaneval_qd·qe·qd2/`) |
| 2026-10-30_qd2갈래_시드44_메시지절제_결과 | `2026-10-02_fig1/report/make_report_q30.py <출력 폴더>` (자료 `out/qd2/` · `out/qd/` · `out/meaneval_qd2/` · `out/meaneval_qd/` · `out/ablate_qd/` · `out/q30_notes/`) |
| 2026-10-30_시드2개_절제_해석 | `2026-10-30_seed2_ablate_interp/make_pdf.sh report.md <출력.pdf>` (자료 = `out/qd/`·`qd2/`·`meaneval_qd*`·`ablate_qd/`) |
| 2026-10-30_논문_최종설계안 | `2026-10-30_paper_plan/make_pdf.sh report.md <출력.pdf>` (설계 문서) |
| 2026-10-30_묘책_2단계학습 | `2026-10-30_stage2_plan/make_pdf.sh report.md <출력.pdf>` (설계 문서) |
| 2026-11-01_통신부진_원인_해결방안 | `2026-11-01_rootcause/make_pdf.sh report.md <출력.pdf>` (분석 문서) |
| 2026-11-05_COLREGs_이진준수율_분석 | `2026-11-05_colregs_binary/make_pdf.sh report.md <출력.pdf>` (분석 문서) |

## 다시 만들기

- Windows · base anaconda python · Edge headless(HTML → PDF, 글꼴 Malgun Gothic)
- 10-07 이후 생성기는 출력 폴더를 인자로 받음: `python runs/2026-10-02_fig1/report/make_report_trunk_n.py <출력 폴더>`
- 그 전 생성기는 출력 경로(Dropbox `Private_Paper_Project`)와 서버 경로(`C:\work\DT_Vessel_v3` 등)가 스크립트에 적혀 있음 — 다른 기계에서는 경로를 고쳐야 돎
- 진단 스크립트(`report/diag/`)는 체크포인트와 GPU 가 필요함. 출력은 `out/diag_*/` 에 이미 있음

## 읽을 때 주의

- 숫자는 로그 값 그대로임. 시드 1개 결과는 단독 주장 못 함(n_ · q_ 배치 = 시드 43 하나, q_ 는 offb 없음)
- `out/` 의 접두어 없는 파일(`_gate.log` · `_timeline.txt` 등)은 n_ 배치 것임. f2_ 때 값은 `out/_f2_unprefixed_2026-10-06/`, q_ 배치 값은 `out/qa/` · `out/qb/` 안에 따로 있음
- 진단(`diag_*`)은 기록용 측정임. 관문 판정은 배치가 남긴 기록(`_rank_v4.json` · `_gate.log` · `out/qa|qb/_gate.log`)이 정본. `diag_trunk_n/` 은 q_ 스펙 단계 1 의 D 항목(n_ 체크포인트 진단)임 — 분기 규칙은 T-A · T-B 관문 기록만 씀
- `out/q_stage1_notes/` = 세션이 실행 중 직접 본 기록(시작 시각·VRAM·우선순위·실행 env·2M 스냅샷 토글). 배치 스크립트가 쓴 파일 아님
- `out/meaneval_q*/` = `meaneval_ckpts.sh` 출력(표본 / 평균 행동 짝, 기록용 · 관문 아님). `_extra_log.txt` = 속도용 추가 프로세스(같은 명령 · 같은 파일 이름) 기록, `out/r0_notes/` = 세션 실행 기록 · 추가 프로세스 스크립트 · 드라이버 로그
- `out/qd/` = qd_ trunk 배치 출력(코드 `feat/fig1-latent` 2cd2fbd, 스펙 `2026-10-28-qd-trunk-design.md`). 순위 관문 v5 기록 = `out/qd/_rank.log` · `_rank_v5.json` · `_rankchk.log`. `out/qd_notes/` = 세션 실행 기록(`runnote.txt`) · 2M 스냅샷(`snap_2M.txt`) · 드라이버 · 평가 로그
- 10-29 병렬 3건(스펙 `2026-10-28-qd-trunk-design.md` §5): `out/qd/` 에 qd_ phase1(갈래 off · comm) 출력이 더해짐(코드 adcb7f2), `out/qe/` = qe_ trunk(예고 PBRS c = 410, `feat/early-pbrs` fa772a3), `out/qd2/` = qd2_ trunk(시드 44, adcb7f2), `out/meaneval_qe/` · `out/meaneval_qd2/` = 평가. `out/q29_notes/` = 세션 실행 기록 · 스냅샷 · 드라이버 · 평가 로그 · 16:23 GPU 드라이버 리셋으로 죽은 평가 로그(`failed_1623/`) · CPU 로 미리 계산한 Fig1 표(`_fig1_cpu_session.md`, 배치 스크립트 표 아님). `out/_qe_try1_18c45d8/` · `out/_qd2_try1_gpu2/` = 다시 띄우기 전 첫 시도(학습 · 체크포인트 없음 / 0.98M 에서 멈춤). GPU 복구(17:57 재부팅) 뒤 곡선 남은 4점 · 갈래 평균 행동 평가 8개를 같은 명령으로 다시 재서 완료(18:05–19:20)
- 10-30 qd2_ 갈래 · 메시지 절제(스펙 `2026-10-28-qd-trunk-design.md` §6): `out/qd2/` 에 qd2_ phase1(시드 44, 갈래 off · comm, 코드 adcb7f2) 출력이 더해짐, `out/meaneval_qd2/` 에 갈래 평균 행동 10 · 12 · 14 · 16M(표본 짝 = 같은 인자 곡선 파일 복사, 새 평가 아님), `out/ablate_qd/` = qd_comm 14 · 16M 메시지 절제 4조건(far56 · shuffle · decl0 · state, 평균 행동, `feat/fig1-latent` 5e678dc 의 `ablate_comm.sh`, 학습 없음). `out/q30_notes/` = 세션 실행 기록 · 갈래 체크포인트 스냅샷 · 드라이버 · 절제 · 평가 로그
- 10-30 저녁 2단계(스펙 `2026-10-30-stage2-far-colregs-design.md`, 코드 c034422): `out/qs/` · `out/qs2/` = 2단계 갈래(시드 43 · 44, trunk qd_ · qd2_ 재사용, 원거리 COLREGs 벌점), `out/qd3/` · `qd4/` · `qd5/` = 시드 45–47 trunk, `out/meaneval_qd3·4·5/` = trunk 평가, `out/ablate_qd2/` = 시드 44 메시지 절제, `out/q30e_notes/` = 세션 실행 기록 · 드라이버 · 평가 로그. 요약 = `runs/2026-10-31_stage2_result/README.md`(PDF 전, 갈래 평균 행동 평가 = 저자 명령 5 는 아직 안 돌림)
- 설계·사전등록은 `docs/superpowers/specs/` 에 있음
