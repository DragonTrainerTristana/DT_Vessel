# 2026-12-28 학습·평가 빠르게 — 학습이 안 나빠지는 것부터 종류별 정리

저자 원칙(12-24): 구조를 바꿔도 학습이 절대 나빠지면 안 됨.
자료 = 12-18 속도 측정(`../2026-12-18_speed/`, Windows DESKTOP RTX 3060) + 이번 코드 검토 + Mac CPU 확인(이 폴더).
학습·평가 코드는 안 바꿈. Mac 확인은 `/tmp` 사본에서 함수만 바꿔 끼워 돌림.
2026-12-31 고침: B 종류를 'GPU 재실행 차이와 같은 수준'이라고 적었는데 잰 적 없음 → 고치고 검사를 C 와 같게 올림(§1·§5·§6). A2 가 작은 학습에서 느려진 기록 추가(§4).

## 0. 결론

- 지금 Fig1 설정에서 **메시지 신경망 계산이 통째로 버려지고 있음**. 출력에 0을 곱하는데 계산은 다 함 → 끄면 가중치·학습 곡선이 비트까지 같음(Mac 확인). update 의 레이더 인코더 일 중 80 %가 여기 들어감
- **레이더도 범위 밖 배까지 전부 계산함**(도달 거리 안 쌍 0.6–4.2 %). 미리 걸러도 값이 비트까지 같음(Mac 확인). 평가에서 큼
- 순서 = A(비트 같음) → B(같은 식, 반올림 순서만 다름) → C(학습 바뀜, 사전 고정 검사). 모델 구조·MoE·통신 설계는 A·B·C 모두 그대로

## 1. 종류 4개

| 종류 | 학습 | 채택 조건 |
|---|---|---|
| A 결과 비트 같음 | 그대로 | 비트 비교 통과 → 토글(기본 끔)로 넣고 골든·미러 검사 |
| B 같은 식, 반올림 순서만 다름 | 가중치 끝자리부터 달라짐. 차이 크기·결과 영향 미측정 | 5 update 차이 크기를 적고, C 와 같은 검사 통과 |
| C 학습 방식 바뀜 | 바뀜 | 기준 먼저 고정 → 시드 43 → 43–45 |
| D 평가 방식만 | 모델 무관, 측정 정밀도만 바뀜 | 저자 결정 + 동등성 확인 |

## 2. 시간 쓰는 곳 (12-18 측정)

- 시드 1개 ≈ 학습 3.5 h + 평가·곡선 7.5 h(중복 4점 제거 전, 제거로 약 40분 줄어듦)
- 학습 update 1번(65,536 결정) = rollout 1.4 s + update 14.6 s. grad step 54.5 ms = forward 12.7 · backward 36.7 · 계측 3.8 · clip 1.1 · Adam 0.5
- 평가 step(env 256) 76–80 ms = 레이더 26 · 정책 22 · env 기타 15 · 지표·나머지 12. GPU 사용률 69–70 %
- 최고 VRAM 9.0 GB(미니배치 512) → 8192 는 23 GB 라 12 GB 카드에 안 들어감

## 3. 발견 1 — 죽은 메시지 신경망 (A1)

- Fig1 실행 env = OFF·comm 둘 다 `VESSEL_COMM_LATENT=0.0` · `VESSEL_AUX_LOSS_SCALE=0.0` (`Python/runs_fig1/2026-10-02_fig1/_run_f.sh:170`·`:174`, 코덱 팔은 `config.py:467` 이 이 값을 강제)
- `networks.py` `aggregate_batch` = 토큰 안 메시지 = `msg × 8 × COMM_LATENT` = 0. 보조손실 = `aux × AUX_LOSS_SCALE` = 0 (`vessel_gym_train.py:1348`)
- 그런데 계산은 다 함
  - rollout·평가 매 step: 모든 배 `msg_actor`(레이더 인코더 + MoE) (`vessel_gym_train.py:445`)
  - update 미니배치마다: 파트너 8척 `msg_actor` 다시 계산(`networks.py:1376`) = 512 × 8 = 4,096 인코더 통과. ctr·critic 은 512씩 → update 인코더 일의 80 %
  - rollout 버퍼에 파트너 레이더 `px` 저장: 65,536 × 8 × 1,080 fp32 = 2.26 GB, `torch.stack` 중 같은 크기 한 번 더. `px·pg·ps·psit` 를 읽는 곳은 `msg_actor` 뿐
- Mac CPU 확인(`run_msgskip.py`, torch 2.6, 3d123a8 사본, qr_ trunk env, 시드 43, env 4 · 3 update, `MessageActor.forward` 만 같은 모양의 0 을 내게 바꿈) → `cmp_base_vs_skip.txt`
  - 가중치 323개 · Adam 상태 301개 · ValueNorm · 학습 CSV 3개(`m.csv`·`m_aux.csv`·`m_ep.csv`) **비트 같음**
  - 다른 것 = 메시지 신경망 Adam 상태 18개가 없어짐. 원래 값이 전부 0(m = v = 0)이라 쓰는 곳 없음
  - 걸린 시간 81 → 28 s(작은 설정 CPU, 참고값. GPU 이득은 Windows 에서 재야 함)
- 아직 안 본 것: comm 팔(코덱 p46)은 시드별 코덱 파일이 Windows 에만 있어 Mac 에서 못 돌림. 같은 ×0 경로라 같을 것으로 봄 → Windows 비트 확인 필요

## 4. 발견 2 — 레이더 범위 밖 배 미리 거르기 (A2)

- 지금 `vessel_gym._radar` = 모든 (배, 다른 배, ray 360) 를 계산한 뒤 min
- 도달 거리 = 56 m + 선체 반대각 7.16 m + 1 m. 더 먼 배는 어떤 ray 도 범위 안에서 못 맞힘 → 빼도 min 값 같음. 남는 쌍은 같은 원소 식(`_obb_cand`)을 그대로 씀
- 시제품 `radar_pf.py`(쌍 걸러 계산 → `scatter_reduce_(amin)`, 동기화 1번)
- Mac CPU 확인 → `radar_check.txt`
  - env 32 · 400 step 레이더 출력 비트 같음, 레이더 시간 40.5 → 8.6 s
  - env 16 · 300 step(근접 쌍 10,534개 지남) 비트 같음
  - A1 과 같이 켠 학습 3 update 가중치·CSV 비트 같음(`cmp_base_vs_skipradar.txt`)
- 효과: 평가에서 큼(레이더 = env 당 비용 56 %). 학습 rollout 은 update 당 약 0.4 s 추정(작음)
- 작은 학습(env 4 · 3 update, Mac CPU, 1회씩)에서는 A1 만 28.1 s, A1 + A2 35.3 s 로 A2 를 켠 쪽이 느렸음 → 학습에 켤지는 GPU 에서 재고 정함

## 5. 종류별 후보

### A — 결과 비트 같음

| # | 내용 | 줄어드는 곳 | 근거·상태 |
|---|---|---|---|
| A1 | 죽은 메시지 계산 끄기(rollout·update·평가) + `px·pg·ps·psit` 저장 안 함 | update 인코더 일 80 %, 평가 정책 일부, VRAM 2–4 GB | Mac 비트 같음. GPU 시간 미측정 |
| A2 | 레이더 미리 거르기 | 평가 레이더 26 ms/step(env 256), rollout 일부 | Mac 비트 같음 |
| A3 | 텔레메트리 GPU 누적 + 인자 검사 끔(`VESSEL_GRAD_TELEMETRY_DEFER=1`·`VESSEL_VALIDATE_ARGS=0`, 3d123a8) | update 14.6 → 13.8 s | Windows Q1: GPU 재실행 잡음 수준만 다름 |
| A4 | 인자 검사 끔을 평가에도(지금은 학습기에서만 적용, `vessel_gym_train.py:896`) | 평가 동기화 `networks.py:879` 5.6 ms/step(env 256) | 값 계산 같음. 실제 이득은 GPU 빈 시간 안 |
| — | 곡선 끝 모델 중복 점 건너뛰기 | 시드당 4점 ≈ 40분 | 이미 함(1e2656c) |

### B — 같은 식, 반올림 순서만 다름

| # | 내용 | 줄어드는 곳 |
|---|---|---|
| B1 | 공유 레이더 인코더를 MoE 전문가마다 따로 → 미니배치 전체 1번 | 망마다 인코더 호출 최대 5 → 1 |
| B2 | ctr·critic 이 같은 입력에 인코더를 두 번 → 한 번(특징 공유) | 인코더 통과 2 → 1 |
| B3 | `cudnn.benchmark` | conv 알고리즘 자동 선택 |
| B4 | fused Adam | Adam 0.5 ms + CPU `.item()` 105회/step(작음) |

- GPU 에서 기본 설정을 다시 돌렸을 때의 차이는 Adam `exp_avg` 한 텐서의 원소 6/480, 최대 1.1e-13 뿐이고 가중치·학습 CSV 는 같았음(Q1 base3)
- B 는 가중치부터 달라질 것으로 예상하고, 크기는 아직 안 잼 → '결과 같음'이라고 말할 근거 없음. C 와 같은 검사를 거친 뒤에만 채택
- torch.compile·CUDA graph = 지금은 비추천. MoE 경로가 미니배치마다 크기가 바뀌고 동기화가 있음, Windows 는 Triton 공식 지원 없음

### C — 학습 바뀜 (사전 고정 검사 필요)

| # | 내용 | 메모 |
|---|---|---|
| C1 | 미니배치 512 → 2048 + LR √4 = 2배(6e-4) | Adam √ 규칙(Malladi 2022). A1 뒤엔 12 GB 에 들어갈 것으로 추정 |
| C2 | epoch 2 → 1 | update 시간 절반, 표본 재사용 줄어듦 |
| 안 함 | env 1024 · rollout 16(Q3 D) | rollout 은 9 % 라 이득 작고 GAE 범위가 바뀜 |
| 안 함 | bf16 | 지금은 계산량보다 커널 수가 문제라 이득 불확실 |

- 검사 기준 제안(결과 전에 고정): 9.04M 평균 행동 도착·배 충돌·Woerner 가 지금 설정 대비 3 pt 안(기존 가드와 같은 값), 시드 43 → 43–45

### D — 평가 방식만

| # | 내용 | 근거 |
|---|---|---|
| D1 | env 256 → 1024(총 결정 같음) | B2 짝 1개: 1102 → 703 s. 동등성 5 시드 미완 |
| D2 | 점수 창 1/4 | 주 평가 −63 % 추정, 신뢰구간 약 2배 넓어짐 |

## 6. 제안 순서

1. Windows 빠른 측정 1번(약 30분 추정, 학습 코드 안 바꿈): 측정 래퍼에 A1·A2 를 이 폴더 방식으로 끼워 5 update 비트 비교(trunk env·comm 팔 env 둘 다) + update·rollout 시간 + VRAM, 평가 1점(`qr_off_s43`) 출력 글자 비교 + step 시간
2. 통과하면 A1·A2·A4 를 토글(기본 끔 = 비트동일)로 학습기에 넣음 — 학습기 본체 수정이라 저자 승인 뒤. 골든·미러 검사기 통과 필수
3. B1·B2 → 5 update 차이 크기 + C 와 같은 검사(시드 43 → 43–45)
4. C 는 A·B 뒤 남는 시간을 보고 저자 결정

예상(추정, 측정 아님): A 만으로 학습 update 1.5–2.5배, 평가(env 256 그대로) 1.3–1.6배.

## 7. 다시 돌리기 (Mac, `/tmp` 사본)

```bash
python3.12 -m venv /tmp/vessel_t26 && /tmp/vessel_t26/bin/pip install "torch==2.6.0" "numpy<2.3"
mkdir -p /tmp/vms/x/y && rsync -a --exclude __pycache__ <클론>/Python /tmp/vms/x/y/   # 3d123a8
cp env.txt run_msgskip.py cmp.py radar_pf.py test_radar_pf*.py /tmp/vms/ && cd /tmp/vms
/tmp/vessel_t26/bin/python run_msgskip.py base base1          # 약 80 s
/tmp/vessel_t26/bin/python run_msgskip.py skip skip1          # 약 30 s
/tmp/vessel_t26/bin/python run_msgskip.py skip_radar skipradar1
/tmp/vessel_t26/bin/python cmp.py out_base1 out_skip1
/tmp/vessel_t26/bin/python test_radar_pf.py 32 && /tmp/vessel_t26/bin/python test_radar_pf_pairs.py
```

- `env.txt` = 12-18 측정 env(`../2026-12-18_speed/out_A_B1_probe/env_vessel.txt`)에서 Windows 경로 3줄만 뺌
- 사본을 `/tmp/vms/x/y/Python` 에 두는 이유 = `config.py` 가 import 때 `Python/../../../models/` 에 폴더를 만듦(Dropbox 에 안 생기게)
