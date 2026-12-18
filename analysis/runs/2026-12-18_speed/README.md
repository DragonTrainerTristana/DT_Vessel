# 2026-12-18 속도 측정 A·B (결과 안 바뀌는 측정만)

저자 지시: A 측정 + B 평가 속도 확인 먼저. 미니배치 8192·곡선 점 수·결정 주기·에피소드 구성(C)은 A·B 결과 본 뒤 저자 결정. 학습·평가 코드 수정 없음.

## 파일

| 파일 | 역할 |
|---|---|
| `speed_profile.py` | 래퍼. `vessel_gym_train.main()`·`eval_ckpt.main()` 을 그대로 돌리며 프로세스 안에서만 함수를 감싸 시간 잼(가중치·난수·출력 불변) |
| `_run_speed.sh` | Windows DESKTOP 한 줄 실행(A·B1·B2·B3 + nvidia-smi 0.5 s) |
| `report_speed.py` | 정리(표준 라이브러리만). 옛 qr 기록 표 + Windows 측정 표 |
| `_report_history.md` | 옛 기록만으로 낸 표(B1·B3 1차) |

정본 = Dropbox `runs/2026-12-18_speed/`(Windows 는 거기서 실행), 이 폴더는 사본.

## 실행 (Windows DESKTOP, 학습·평가 안 돌 때)

```bash
bash ~/Dropbox/Private_Paper_Project/0702_NewVessel/runs/2026-12-18_speed/_run_speed.sh
```

- 약 1–1.5 h, GPU 1장. 결과 = Dropbox `runs/2026-12-18_speed/out/_report.md`
- `VESSEL_SPEED_FULL4096=1` 이면 4096 env 정식 평가도 돎(1.5–2.5 h 추가). 처리량 탐침(256·1024·4096)은 항상 돎
- 학습 측정 env = qr_ trunk 와 같음(`_run_f.sh` export + qr `_batch_env.txt`). 헤더·upd=0 grad/ppo 줄을 qr_ trunk 로그와 대조함

## 측정 항목

- A 학습 10 update(시드 43, 처음부터): `VESSEL_TIMING=1` roll/upd · W1 grad step 1번 ms(동기화 없음) · W2 forward/backward/계측/clip/optimizer ms · W3 torch.profiler(구간 CPU·GPU ms, 동기화 횟수·호출 위치, GPU 바쁨 %)
- B1 평가 결정 1번 profile(qr_off_s43, env 256): burn-in 창 vs 평가 창
- B2 env 256·1024·4096 처리량 탐침 + 정식 평가(곡선 인자) 256 두 번·1024 → 출력 글자 비교
- B3 qr·qr2·qr3 평가 파일 원본 끝난 시각 → 동시 실행 겹침

## 옛 기록으로 이미 나온 것 (`_report_history.md`)

- 순차 평가 단계 실효 45–56k dec/s(곡선 55–56k, lr/lrm 45k). 작업 안 burn-in 57–65k → 평가 창 43–56k = 평가 창 15–25 % 느림
- `VESSEL_F_EVAL_JOBS` 동시 실행 = qr2 연장·qr3 전 단계에서 실제로 돎(작업당 첫 dec/s 12–17k, 혼자면 53–66k). 단계 실효는 순차보다 느림: 곡선 55.5k → 43.5–43.7k, 평가 45k → 37k(qr3 phase1 평가 21.6k, 157분)
- 학습 3.1–3.3k dec/s 대비 평가 forward+env 는 약 20배 빠름 → 학습 시간 대부분은 update 로 추정(A 로 확인)

## 코드 검토 (B2, 안 바꿈)

- 시나리오 난수 = env 전체 하나의 `torch.Generator`(`vessel_gym.py:879`), 스폰·목표·초기 속도·레이더 탈락을 `[E,N,…]` 모양으로 뽑음 → env 수가 바뀌면 모든 추첨이 바뀜
- 정식 평가는 에이전트당 결정 수가 고정 → env 4배면 에피소드도 약 4배 = 다른 표본. 글자까지 같은 지표는 구조상 불가
- 에피소드별 시드(env 번호·재스폰 횟수 해시)로 바꾸면 env e 의 장면은 E 와 무관해질 수 있음. 그래도 배치 크기에 따라 cuBLAS·cuDNN 커널이 달라 마지막 비트가 다를 수 있고, 16척이 한 env 를 공유해 에피소드가 독립이 아님 → 통계 동등까지만 기대
