# 2026-12-18 속도 측정 A·B (결과 안 바뀌는 측정만)

저자 지시: A 측정 + B 평가 속도 확인 먼저. 미니배치 8192·곡선 점 수·결정 주기·에피소드 구성(C)은 A·B 결과 본 뒤 저자 결정. 학습·평가 코드 수정 없음.

12-18 저자 수정 반영:
- `VESSEL_F_EVAL_JOBS=1` 고정 → `feat/fig1-latent` f1b5286(`_run_f.sh`, 1 아닌 값 주면 멈춤)
- B2 목적 변경 = 처리량 탐침은 dec/s 만 · 정식 비교는 총 결정 수 고정 + env 수만 바꿈 → 지표가 신뢰구간 안에서 같은지. 4096 정식 평가 뺌
- 평가 규모 자료(점당 에피소드·점 수·에이전트당 결정·신뢰구간·2배 폭 허용 시 시간) 추가
- MoE tolist(`networks.py:175`) 몫 따로 · 인자 검사·GRAD_TELEMETRY 끄기 숫자 불변 확인(A4)

## 12-18 추가 (저자 승인·요청)

- 곡선 끝 모델 중복 점 제거 = `feat/fig1-latent` 1e2656c. 원인: 3aa51b9 건너뛰기가 `cmp`(바이트) 비교인데 torch.save 가 파일 이름을 zip 안에 적어 바이트가 항상 다름 → 한 번도 안 걸림. `same_ckpt.py`(내용 비교, 텐서 비트)로 바꿈. 불일치·읽기 실패면 예전처럼 평가. Mac 확인: 같은 모델 건너뜀 · 가중치 1e-7 차이·스냅샷 키 차이·파일 없음은 평가함
- 요청 1(학습 로그 곡선) = `train_vs_curve.py` → `train_vs_curve.md`·`.png`(qr·qr2·qr3, Mac)
- 요청 2(창 안 시작 + drain) = `eplog.py`(평가 코드 안 바꾸고 에피소드 기록) + `eplog_bias.py`(창 W·drain D 별 집계 흉내) + `_run_eplog.sh`(Windows, 약 1 h, `_run_speed.sh` 뒤). Mac 작은 실행에서 흉내 결과 = 평가 출력(에피소드 수·비율) 같음

## 파일

| 파일 | 역할 |
|---|---|
| `speed_profile.py` | 래퍼. `vessel_gym_train.main()`·`eval_ckpt.main()` 을 그대로 돌리며 프로세스 안에서만 함수를 감싸 시간 잼(가중치·난수·출력 불변). `--plain` 창 없음 · `--no_validate` 분포 인자 검사 끔 |
| `cmp_ckpt.py` | 체크포인트 두 개의 가중치·Adam·ValueNorm·결정 수 비트 비교 |
| `_run_speed.sh` | Windows DESKTOP 한 줄 실행(A·A4·B1·B2·B3 + nvidia-smi 0.5 s) |
| `report_speed.py` | 정리(표준 라이브러리 + Fig1 지표 파서). 옛 qr 기록 표 + Windows 측정 표 |
| `_report_history.md` | 옛 기록만으로 낸 표 |

정본 = Dropbox `runs/2026-12-18_speed/`(Windows 는 거기서 실행), 이 폴더는 사본.

## 실행 (Windows DESKTOP, 학습·평가 안 돌 때)

```bash
bash ~/Dropbox/Private_Paper_Project/0702_NewVessel/runs/2026-12-18_speed/_run_speed.sh
```

- 약 2.5–3.5 h, GPU 1장(대부분 B2 주 평가 10번). 결과 = Dropbox `runs/2026-12-18_speed/out/_report.md`
- 다른 학습·평가 python 이 돌면 이 스크립트만 시작 전에 끝남(`exit 1`). 다른 프로세스는 안 죽임. 스크립트가 끄는 건 자기가 띄운 nvidia-smi 기록기뿐
- `VESSEL_SPEED_NREP`(기본 5) = B2 평가 시드 수
- 학습 측정 env = qr_ trunk 와 같음(`_run_f.sh` export + qr `_batch_env.txt`). 헤더·upd=0 grad/ppo 줄을 qr_ trunk 로그와 대조함

## 측정 항목

- A 학습 10 update(시드 43, 처음부터): `VESSEL_TIMING=1` roll/upd · W1 grad step 1번 ms(계측 없음) · W2 forward/backward/계측/clip/optimizer ms · W3 torch.profiler(구간 CPU·GPU ms, 동기화 호출 위치별 막힌 시간·뒤 GPU 쉼) → MoE tolist 몫
- A4 5 update × 3(기본 · 기본 다시 = 대조 · 인자 검사 끔 + `GRAD_TELEMETRY=0`) → 비트 비교 + 속도
- B1 평가 결정 1번 profile(qr_off_s43, env 256): burn-in 창 vs 평가 창
- B2 처리량 탐침 env 64·256·1024·4096(dec/s 만) + 주 평가(lrm 명령) 평가 시드 5개 × {env 256 × (burn-in 2400 + 10000), env 1024 × (600 + 2500)} = 총 결정 같음 → 평균 차 95 % CI · 한 번 평가 반폭(평가 시드 단위)
- B3 qr·qr2·qr3 평가 파일 원본 끝난 시각 → 동시 실행 겹침

## 옛 기록으로 이미 나온 것 (`_report_history.md`)

- 순차 평가 단계 실효 45–56k dec/s(곡선 55–56k, lr/lrm 45k). 작업 안 burn-in 57–65k → 평가 창 43–56k = 평가 창 15–25 % 느림
- `VESSEL_F_EVAL_JOBS` 동시 실행 = qr2 연장·qr3 전 단계에서 실제로 돎(작업당 첫 dec/s 12–17k, 혼자면 53–66k). 단계 실효는 순차보다 느림: 곡선 55.5k → 43.5–43.7k, 평가 45k → 37k(qr3 phase1 평가 21.6k, 157분)
- 학습 3.1–3.3k dec/s 대비 평가 forward+env 는 약 20배 빠름 → 학습 시간 대부분은 update 로 추정(A 로 확인)
- 평가 규모: 주 평가 점당 에피소드 30–36k · Woerner 조우 37–42만(에이전트당 2400 + 10000), 곡선 점당 10–11k(2400 + 3000 + drain 3000). 시드당 주 평가 8개 · 곡선 25점
- 곡선 끝 모델 점 16.0563M·24.0517M = step16M·step24M 과 출력 글자까지 같음(6쌍 모두) → 시드당 4점 중복(건너뛰기 검사가 파일 바이트 비교라 안 걸림)
- 신뢰구간: 로그엔 합친 지표뿐 → env·시드로 묶은 폭은 계산 불가. 이항 하한(독립 가정, 실제보다 좁음) = 주 평가 도착·충돌 ±0.4–0.5 pt, Woerner ±0.15 pt, 곡선 점 ±0.9 pt. 실제 폭은 B2 반복으로
- 2배 폭 허용(점수 창 1/4 가정): 주 평가 점당 18.6 → 6.8 분(−63 %), 곡선 9.9 → 7.1 분(−28 %). burn-in 도 1/4 이면 −75 %·−47 %(B2 의 burn-in 600 팔이 같아야 씀)

## Mac 확인 (CPU, torch 2.6, 작은 설정 5 update)

- `--no_validate` + `GRAD_TELEMETRY=0` → 가중치·Adam·ValueNorm 649개·학습 CSV 3개 비트 같음(기본 두 번도 비트 같음). GPU 에서는 A4 로 다시 봄
- `GRAD_TELEMETRY=0` 이면 `[grad]`·`[ppo] approx_kl` 줄이 안 나옴 → 이 줄을 읽는 보고서 생성기는 못 씀

## 코드 검토 (B2, 안 바꿈)

- 시나리오 난수 = env 전체 하나의 `torch.Generator`(`vessel_gym.py:879`), 스폰·목표·초기 속도·레이더 탈락을 `[E,N,…]` 모양으로 뽑음 → env 수가 바뀌면 모든 추첨이 바뀜. 글자까지 같은 지표는 구조상 불가(저자 동의)
- env 4배 + 총 결정 고정이면 에이전트당 창이 1/4 → burn-in(2400 → 600)과 창 끝 절단(drain 0)도 같이 바뀜. B2 가 다르게 나오면 원인 후보 = 이 둘
