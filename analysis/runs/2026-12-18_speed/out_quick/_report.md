# 빠른 측정 결과 (_run_quick.sh)

```
host=DESKTOP-JA8O9SS start=2026-12-18 18:24:13
clone=/c/work/DT_Vessel_v3 HEAD=3d123a8f45cf889f1446011976664a7e9aa4d5c4 tracked_changes=0
torch 2.6.0+cu124 cuda 12.4 NVIDIA GeForce RTX 3060
```

## Q1 A4 비트 차이 원인 나누기 (5 update, A4 기본 a4_base.pt 와 비교)

- base3 = 기본 다시 · val0 = 인자 검사만 끔 · tel0 = GRAD_TELEMETRY 만 끔 · tog2 = A4 tog 다시(둘 다 끔) · defer = 텔레메트리 GPU 누적 · both = 누적 + 인자 검사 끔

```
a4_base vs base3: 다름 — 비교 787개, 다른 것 1개: optimizer_state_dict.state.0.exp_avg[다른 원소 6/480, 최대 |차| 1.14e-13, 최대 상대 8.64e-07]
  csv 같음
  csv_aux 같음
  csv_ep 같음
  [grad]·[ppo] 줄 A4 기본과 같음
  roll=1.4s upd=14.6s
a4_base vs val0: 비트 같음 — 비교 787개, 다른 것 0개
  csv 같음
  csv_aux 같음
  csv_ep 같음
  [grad]·[ppo] 줄 A4 기본과 같음
  roll=1.4s upd=14.5s
a4_base vs tel0: 비트 같음 — 비교 787개, 다른 것 0개
  csv 같음
  csv_aux 같음
  csv_ep 같음
  [grad]·[ppo] 줄 다름(텔레메트리 끈 팔은 줄 없음)
  roll=1.4s upd=13.4s
a4_base vs tog2: 다름 — 비교 787개, 다른 것 1개: optimizer_state_dict.state.0.exp_avg[다른 원소 7/480, 최대 |차| 1.71e-13, 최대 상대 8.64e-07]
  csv 같음
  csv_aux 같음
  csv_ep 같음
  [grad]·[ppo] 줄 다름(텔레메트리 끈 팔은 줄 없음)
  roll=1.5s upd=13.4s
a4_base vs defer: 다름 — 비교 787개, 다른 것 1개: optimizer_state_dict.state.0.exp_avg[다른 원소 1/480, 최대 |차| 1.71e-13, 최대 상대 3.57e-07]
  csv 같음
  csv_aux 같음
  csv_ep 같음
  [grad]·[ppo] 줄 A4 기본과 같음
  roll=1.4s upd=13.9s
a4_base vs both: 다름 — 비교 787개, 다른 것 1개: optimizer_state_dict.state.0.exp_avg[다른 원소 1/480, 최대 |차| 1.71e-13, 최대 상대 3.57e-07]
  csv 같음
  csv_aux 같음
  csv_ep 같음
  [grad]·[ppo] 줄 A4 기본과 같음
  roll=1.4s upd=13.8s
a4_tog vs tog2(A4 tog 다시): 다름 — 비교 787개, 다른 것 1개: optimizer_state_dict.state.0.exp_avg[다른 원소 1/480, 최대 |차| 1.71e-13, 최대 상대 3.57e-07]
```

## Q2 평가 step 분해 (qr_off_s43, 평가 구간)

- plain = 계측 없는 step. 구간 ms = sect 창(구간 앞뒤 cuda 동기화, 겹침이 없어져 plain 보다 조금 김). 지표 기록·나머지 = sect step − env − 정책 − Woerner(= eval_ckpt 지표 계산·eval_scripted 타각 누적·프레임 쌓기·파이썬)
- GPU % = plain 창 동안 nvidia-smi 표본 평균(0.1 s, 괄호 = 표본 수) · GPU 빈 ms = (1 − GPU %) × plain = 동기화·CPU 빈틈을 다 없애도 줄일 수 있는 최대치
- 연산 = aten 연산 수(뷰 제외, GPU 출력) ≈ 커널 실행 수

### 곡선(eval_ckpt, 표본 행동)

| E | plain ms | dec/s | GPU % | GPU 빈 ms | VRAM MB | sect ms | 레이더 | 동역학 | env 기타(보상·obs·재스폰·판정) | 정책(comm_gather·ctr_actor) | Woerner | 지표 기록·나머지 | 동기화/step | 연산/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 45.1 | 22688 | 45 (25) | 24.8 | 402 | 47.0 | 6.7 | 3.2 | 13.7 | 11.9 | 0.0 | 11.5 | 8 | 3256 |
| 256 | 75.7 | 54076 | 69 (28) | 23.8 | 834 | 78.0 | 26.0 | 3.2 | 14.7 | 22.4 | 0.0 | 11.7 | 8 | 3573 |
| 1024 | 210.1 | 77981 | 92 (39) | 17.1 | 2920 | 227.1 | 104.9 | 5.5 | 25.5 | 72.0 | 0.0 | 19.3 | 8 | 4350 |
| 4096 | 754.8 | 86822 | 98 (55) | 12.5 | 11332 | 759.3 | 407.4 | 4.1 | 34.9 | 277.1 | 0.0 | 35.8 | 8 | 4408 |

- plain 맞춤: step ≈ 31.4 ms + 176.5 µs × E · 처리량 상한(E→∞) = 16 / b = 90662 dec/s

| 구간 | a (ms, E 무관) | b (µs/env) | env 당 몫(b 합 대비) | E=256 에서 ms | E=1024 에서 ms |
|---|---|---|---|---|---|
| 레이더 | 1.3 | 99.3 | 56 % | 26.7 | 102.9 |
| 동역학 | 3.8 | 0.2 | 0 % | 3.8 | 4.0 |
| env 기타(보상·obs·재스폰·판정) | 15.3 | 5.0 | 3 % | 16.6 | 20.5 |
| 정책(comm_gather·ctr_actor) | 6.0 | 66.1 | 37 % | 22.9 | 73.7 |
| Woerner | 0.0 | 0.0 | 0 % | 0.0 | 0.0 |
| 지표 기록·나머지 | 11.3 | 6.1 | 3 % | 12.9 | 17.5 |
| 합(sect) | 37.7 | 176.6 | 100 % | | |

### 주 평가(eval_scripted, 평균 행동)

| E | plain ms | dec/s | GPU % | GPU 빈 ms | VRAM MB | sect ms | 레이더 | 동역학 | env 기타(보상·obs·재스폰·판정) | 정책(comm_gather·ctr_actor) | Woerner | 지표 기록·나머지 | 동기화/step | 연산/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 48.7 | 21011 | 43 (27) | 27.8 | 402 | 52.8 | 6.7 | 3.1 | 13.6 | 11.6 | 5.6 | 12.2 | 25 | 3616 |
| 256 | 79.8 | 51333 | 70 (29) | 23.6 | 838 | 85.1 | 26.1 | 3.1 | 14.7 | 22.4 | 6.5 | 12.4 | 24 | 3835 |
| 1024 | 219.9 | 74491 | 87 (40) | 28.5 | 2934 | 222.3 | 104.6 | 3.4 | 19.8 | 72.0 | 6.1 | 16.4 | 37 | 4845 |
| 4096 | 761.1 | 86111 | 98 (56) | 13.6 | 11398 | 767.8 | 405.9 | 3.1 | 34.4 | 275.9 | 11.6 | 36.8 | 35 | 4886 |

- plain 맞춤: step ≈ 36.8 ms + 176.9 µs × E · 처리량 상한(E→∞) = 16 / b = 90438 dec/s

| 구간 | a (ms, E 무관) | b (µs/env) | env 당 몫(b 합 대비) | E=256 에서 ms | E=1024 에서 ms |
|---|---|---|---|---|---|
| 레이더 | 1.3 | 98.9 | 56 % | 26.7 | 102.6 |
| 동역학 | 3.2 | -0.0 | -0 % | 3.2 | 3.2 |
| env 기타(보상·obs·재스폰·판정) | 13.6 | 5.1 | 3 % | 15.0 | 18.9 |
| 정책(comm_gather·ctr_actor) | 6.0 | 65.8 | 37 % | 22.8 | 73.4 |
| Woerner | 5.5 | 1.4 | 1 % | 5.9 | 7.0 |
| 지표 기록·나머지 | 10.9 | 6.3 | 4 % | 12.5 | 17.3 |
| 합(sect) | 40.6 | 177.5 | 100 % | | |

### 레이더 상세 (주 평가 창, ops 창에서 잼)

- 계산 방식(vessel_gym._radar): ray 360개 × 배마다, 대상 = 다른 배 전부(OBB slab 판정) + 장애물 원 K + 벽 4. **범위 밖 대상을 미리 거르지 않음** — 모든 (배, 다른 배, ray) 를 계산한 뒤 min. 다른 배 축은 임시 텐서 [E,N,Jc,360] fp32 를 12 MB 안으로 청크

| E | 레이더 호출/step | 레이더 ms | ray 당 대상 | Jc(청크 폭) | 타선 루프 횟수 | 가장 큰 중간 텐서 | MB | 도달 거리 안 타선 쌍 % | env 연산/step |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 1.27 | 6.7 | 타선 15 + 장애물 0 + 벽 4 | 8 | 2 | [64, 16, 8, 360] float32 (aten.mul.Tensor) | 11.2 | 4.2 | 1692 |
| 256 | 1.52 | 26.1 | 타선 15 + 장애물 0 + 벽 4 | 2 | 8 | [256, 16, 2, 360] float32 (aten.mul.Tensor) | 11.2 | 3.0 | 2004 |
| 1024 | 2.00 | 104.6 | 타선 15 + 장애물 0 + 벽 4 | 1 | 16 | [1024, 16, 360] float32 (aten.mul.Tensor) | 22.5 | 1.7 | 2798 |
| 4096 | 2.00 | 405.9 | 타선 15 + 장애물 0 + 벽 4 | 1 | 16 | [4096, 16, 360] float32 (aten.mul.Tensor) | 90.0 | 0.6 | 2856 |

- 도달 거리 = 레이더 범위 + 선체 반대각 + 1 m. 이보다 먼 타선은 어떤 ray 에서도 t ≥ 범위 → best(초기값 = 범위) 그대로 → 미리 걸러도 값이 같음(min 은 순서 무관)
- 다른 구간의 가장 큰 출력 텐서(주 평가, E=1024):

  - comm_gather: [1024, 16, 8, 1080] float32 540.0 MB (aten.index.Tensor)
  - ctr_actor: [14735, 32, 184] float32 331.0 MB (aten.new_empty.default)
  - rest: [1024, 16, 3, 360] float32 67.5 MB (aten.roll.default)
  - env._build_obs: [1024, 16, 369] float32 23.1 MB (aten.cat.default)
  - env: [1024, 16, 360] float32 22.5 MB (aten.index_copy.default)
  - env._radar: [1024, 16, 360] float32 22.5 MB (aten.mul.Tensor)
  - env._reward: [1024, 16, 135] float32 8.4 MB (aten.add.Tensor)
  - woerner.observe: [1024, 16, 16, 2] float32 2.0 MB (aten.sub.Tensor)

### 동기화 위치 (sync 창: 호출/step · 그 호출에서 CPU 가 막힌 ms/step)

- 막힌 시간 = CPU 가 GPU 의 앞 작업을 기다린 시간(이 동안 GPU 는 일하는 중). 동기화를 없애 줄일 수 있는 건 막힌 시간이 아니라 동기화 뒤 GPU 가 노는 시간(위 표 GPU 빈 ms 가 상한)

- 주 평가 E=256: 동기화 24/step(지표 쪽 18) — __float__ @ colregs_woerner.py:259 6회 0.08 ms · __bool__ @ colregs_woerner.py:213 2회 0.05 ms · __float__ @ eval_scripted.py:167 2회 0.03 ms · __float__ @ eval_scripted.py:168 2회 0.03 ms · __float__ @ eval_scripted.py:169 2회 0.03 ms · __float__ @ eval_scripted.py:170 2회 0.02 ms · tolist @ networks.py:175 2회 0.04 ms · __bool__ @ networks.py:879 2회 5.60 ms · tolist @ vessel_gym.py:1911 1회 0.76 ms · tolist @ eval_ckpt.py:792 1회 0.04 ms · __bool__ @ networks.py:884 1회 0.01 ms · tolist @ eval_ckpt.py:701 1회 0.03 ms · __float__ @ colregs_woerner.py:249 1회 0.02 ms
- 주 평가 E=1024: 동기화 37/step(지표 쪽 31) — __float__ @ colregs_woerner.py:259 16회 0.24 ms · __float__ @ colregs_woerner.py:249 2회 0.06 ms · __bool__ @ colregs_woerner.py:213 2회 0.12 ms · __float__ @ eval_scripted.py:167 2회 0.04 ms · __float__ @ eval_scripted.py:168 2회 0.03 ms · __float__ @ eval_scripted.py:169 2회 0.04 ms · __float__ @ eval_scripted.py:170 2회 0.03 ms · tolist @ networks.py:175 2회 0.07 ms · __bool__ @ networks.py:879 2회 27.32 ms · tolist @ vessel_gym.py:1911 1회 4.31 ms · tolist @ eval_ckpt.py:792 1회 0.36 ms · __bool__ @ networks.py:884 1회 0.02 ms · tolist @ eval_ckpt.py:701 1회 0.25 ms
- 곡선 E=256: 동기화 8/step(지표 쪽 2) — tolist @ networks.py:175 2회 0.04 ms · __bool__ @ networks.py:879 2회 5.73 ms · tolist @ vessel_gym.py:1911 1회 1.54 ms · tolist @ eval_ckpt.py:792 1회 0.04 ms · __bool__ @ networks.py:884 1회 0.01 ms · tolist @ eval_ckpt.py:701 1회 0.03 ms
- 곡선 E=1024: 동기화 8/step(지표 쪽 2) — tolist @ networks.py:175 2회 0.07 ms · __bool__ @ networks.py:879 2회 27.26 ms · tolist @ vessel_gym.py:1911 1회 4.55 ms · tolist @ eval_ckpt.py:792 1회 0.36 ms · __bool__ @ networks.py:884 1회 0.02 ms · tolist @ eval_ckpt.py:701 1회 0.31 ms

## Q3 파일럿 준비 (5 update, 판정에 안 씀)

| 설정 | update 당 결정 | grad step/update | grad step ms(W1) | forward·backward·텔레·clip·Adam ms(W2) | update s | rollout s | 최고 VRAM MB | 결정 1M 당 update s | 비고 |
|---|---|---|---|---|---|---|---|---|---|
| 기준(A4, env 128·512×2) | 65,536 | 256 | 54.5(A W1) | 12.7·36.7·3.8·1.1·0.5 | 14.6 | 1.4 | 8,958(A) | 222.8 | _run_speed.sh A·A4 |
| B(env 128·8192×4) | 65,536 | 32 | 6082.6 | 1063.8·5533.9·4.5·1.2·0.5 | 201.1 | 1.6 | 22992 | 3068.5 |  |
| Be2(env 128·8192×2) | 65,536 | 16 | 6055.9 | 1066.1·5507.1·4.0·1.1·0.5 | 100.7 | 1.6 | 22990 | 1536.6 |  |
| D(env 1024·16384×4) | 262,144 | 64 | 24765.8 | 5330.6·19584.4·4.1·1.1·0.5 | 1594.7 | 4.4 | 62076 | 6083.3 |  |

- update s·rollout s = 5번째 update(VESSEL_TIMING). 결정 1M 당 update s = update s ÷ update 당 결정 × 1M. 학습 곡선은 파일럿에서
