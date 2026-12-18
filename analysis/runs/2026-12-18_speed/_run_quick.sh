#!/bin/bash
# 2026-12-18 빠른 측정(저자 요청: A·B1·탐침 먼저, B2 본평가 반복은 평가 방식 정한 뒤). 결과가 안 바뀌는 측정만, 약 25분, GPU 1장.
# Windows DESKTOP Git Bash, 학습·평가가 안 돌 때(_run_speed.sh 를 멈춘 뒤), 클론을 feat/fig1-latent 최신으로 받은 뒤 한 줄:
#   VESSEL_PY=/c/Users/sengh/AppData/Local/Programs/Python/Python310/python.exe bash ~/Dropbox/Private_Paper_Project/0702_NewVessel/runs/2026-12-18_speed/_run_quick.sh
# Q1 A4 비트 차이 원인 나누기: 5 update × 6 (기본 다시 · 인자 검사만 끔 · 텔레메트리만 끔 · A4 tog 다시 · 텔레메트리 GPU 누적 · 누적+검사 끔)
#    → 각각 A4 기본(_speed_tmp/a4_base.pt) 과 가중치·Adam·ValueNorm·CSV 비트 비교 + update 시간
# Q2 평가 step 분해: env 64·256·1024·4096 × {곡선 = eval_ckpt 표본 행동, 주 평가 = eval_scripted 평균 행동}
#    plain(계측 없음 step ms) · sync(동기화 위치별 횟수·막힌 시간) · sect(구간 동기화: 레이더·동역학·env 기타·정책·Woerner·지표 기록)
#    · ops(aten 연산 수 ≈ 커널 실행 수, 구간별 가장 큰 텐서, 레이더 도달 거리 안 타선 쌍 비율) + nvidia-smi 0.1 s
#    → 구간마다 step = a + b·E 맞춤(env 당 0.175 ms 를 누가 쓰는지)
# Q3 파일럿 준비(판정에 안 씀): B = env 128·미니배치 8192×4 epoch, Be2 = 8192×2 epoch, D = env 1024·rollout 16·미니배치 16384×4 epoch 를 5 update
#    → grad step ms·update 시간·최고 VRAM(D 가 12 GB 에 들어가는지)
# 결과 = 이 폴더 out_quick/ → 끝에 out_quick/_report.md
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
CLONE=${VESSEL_SPEED_CLONE:-/c/work/DT_Vessel_v3}
PY=${VESSEL_PY:-$HOME/anaconda3/envs/mltest/python.exe}
CK=${VESSEL_CKPT_DIR:-$HOME/VESSEL_checkpoints/comm_intent}
CKPT=$CK/qr_off_s43.pt
O=$HERE/out_quick; TMPD=$CLONE/Python/_speed_tmp; WP=$HERE/speed_profile.py
SCR=$CLONE/Python/runs_fig1/2026-10-01_scripted/eval_scripted.py

_busy=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine" 2>/dev/null \
  | grep -c "vessel_gym_train\|eval_ckpt\|eval_scripted\|dagger_init\|comm_codec\|eval_mean")
[ "${_busy:-0}" -eq 0 ] || { echo "★멈춤: 학습·평가 python ${_busy}개 도는 중 — 그것들은 그대로 두고 이 스크립트만 끝냄"; exit 1; }
[ -x "$PY" ] || { echo "★멈춤: python 없음($PY) — VESSEL_PY 로 줄 것"; exit 1; }
grep -q GRAD_TELEMETRY_DEFER "$CLONE/Python/config.py" || { echo "★멈춤: 클론이 옛 코드 — git pull --ff-only origin feat/fig1-latent 먼저"; exit 1; }
[ -f "$TMPD/a4_base.pt" ] || { echo "★멈춤: $TMPD/a4_base.pt 없음(_run_speed.sh 의 A4 결과)"; exit 1; }
[ -f "$CKPT" ] && [ -f "$SCR" ] || { echo "★멈춤: $CKPT 또는 $SCR 없음"; exit 1; }
[ -e "$O" ] && { echo "★멈춤: $O 가 이미 있음 — 옮기거나 지운 뒤 다시"; exit 1; }
mkdir -p "$O"
mark() { echo "$(date '+%Y/%m/%d %H:%M:%S.%3N') $*" | tee -a "$O/phases.txt"; }
{ echo "host=$(hostname) start=$(date '+%F %T')"
  echo "clone=$CLONE HEAD=$(git -C "$CLONE" rev-parse HEAD) tracked_changes=$(git -C "$CLONE" status --short --untracked-files=no | wc -l)"
  "$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(0))"
} > "$O/env.txt" 2>&1
cat "$O/env.txt"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm \
  --format=csv,noheader,nounits -lms 100 > "$O/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
cd "$CLONE/Python" || exit 1
export PYTHONIOENCODING=utf-8

# ── 학습 env = _run_speed.sh A 와 같음(qr_ trunk) ──
train_env() {
  export VESSEL_COMM_EXT=1 VESSEL_DYN_PROFILE=imo VESSEL_OBSTACLES=none VESSEL_CROSSING=0 VESSEL_BRANCH_WARMUP=2400
  export VESSEL_RUN_PREFIX=spd_ VESSEL_ROLE_PROMISE_PEN=20 VESSEL_COLREGS_FAR_RANGE=0 VESSEL_COLREGS_FAR_MODE=full
  export VESSEL_ROLE_JUDGE=v2 VESSEL_FORWARD_COEF=0 VESSEL_TIME_PENALTY=0.035 VESSEL_RISK_DCPA_GATE_M=48
  export VESSEL_ACTION_MODE=course VESSEL_ROLE_V2_PRIMARY=cum VESSEL_ROLE_V2_RES_F6=1 VESSEL_REWARD_RANGE=56
  export VESSEL_ENTROPY_BONUS=0 VESSEL_LOGSTD_MIN=-3.0 VESSEL_LOGSTD_INIT0=-2.0 VESSEL_GRAD_TELEMETRY=1
  export VESSEL_USE_COMM=1 VESSEL_MSG_DIM=6 VESSEL_COMM_LATENT=0.0 VESSEL_AUX_LOSS_SCALE=0.0 VESSEL_COMM_FIELDS=state VESSEL_PARTNER_RANGE=56
  export VESSEL_CKPT_DIR=$CK VESSEL_OUT_DIR=$TMPD
  source ./common_env.sh && common_env
}
TA="--arm ON --comm_on_at 0 --vessels 16 --ring 1.0 --crossing 0 --max_partners 8 --seed 43"

# ── Q1: 5 update × 6, 창 없음(학습기만) ──
( train_env
  for c in base3:1:0:1 val0:1:0:0 tel0:0:0:1 tog2:0:0:0 defer:1:1:1 both:1:1:0; do
    IFS=: read -r t g d v <<< "$c"
    mark "Q1_$t 시작"
    VESSEL_TIMING=1 VESSEL_GRAD_TELEMETRY=$g VESSEL_GRAD_TELEMETRY_DEFER=$d VESSEL_VALIDATE_ARGS=$v "$PY" -u vessel_gym_train.py $TA \
      --envs 128 --rollout 32 --steps 327680 --save "$TMPD/q1_$t.pt" --csv "$TMPD/q1_$t.csv" > "$O/Q1_$t.log" 2>&1
    mark "Q1_$t 끝 rc=$?"
  done
  { for t in base3 val0 tel0 tog2 defer both; do
      echo "a4_base vs $t: $("$PY" "$HERE/cmp_ckpt.py" "$TMPD/a4_base.pt" "$TMPD/q1_$t.pt" 2>&1 | tail -1)"
      for f in "" _aux _ep; do cmp -s "$TMPD/a4_base$f.csv" "$TMPD/q1_$t$f.csv" && echo "  csv$f 같음" || echo "  csv$f 다름"; done
      diff <(grep -E '^\[(grad|ppo)\]' "$O/../out/A4_base.log") <(grep -E '^\[(grad|ppo)\]' "$O/Q1_$t.log") > /dev/null \
        && echo "  [grad]·[ppo] 줄 A4 기본과 같음" || echo "  [grad]·[ppo] 줄 다름(텔레메트리 끈 팔은 줄 없음)"
      echo "  $(grep -oE 'roll=[0-9.]+s upd=[0-9.]+s' "$O/Q1_$t.log" | tail -1)"
    done
    echo "a4_tog vs tog2(A4 tog 다시): $("$PY" "$HERE/cmp_ckpt.py" "$TMPD/a4_tog.pt" "$TMPD/q1_tog2.pt" 2>&1 | tail -1)"
  } > "$O/Q1_compare.txt"
  cat "$O/Q1_compare.txt" )

# ── Q2: 평가 step 분해 — 주 평가 env(lrm_eval.sh 와 같음, off 팔) ──
( source ./common_env.sh && common_env
  export VESSEL_COMM_EXT=1 VESSEL_DYN_PROFILE=imo VESSEL_OBSTACLES=none VESSEL_CROSSING=0 VESSEL_CKPT_DIR=$CK
  export VESSEL_ROLE_PROMISE_PEN=20 VESSEL_COLREGS_FAR_RANGE=0 VESSEL_COLREGS_FAR_MODE=full
  export VESSEL_ROLE_JUDGE=v2 VESSEL_FORWARD_COEF=0 VESSEL_TIME_PENALTY=0.035 VESSEL_RISK_DCPA_GATE_M=48 VESSEL_ACTION_MODE=course
  export VESSEL_ROLE_V2_PRIMARY=cum VESSEL_ROLE_V2_RES_F6=1 VESSEL_REWARD_RANGE=56
  export VESSEL_USE_COMM=1 VESSEL_MSG_DIM=6 VESSEL_COMM_LATENT=0.0 VESSEL_AUX_LOSS_SCALE=0.0 VESSEL_COMM_FIELDS=state VESSEL_PARTNER_RANGE=56
  unset VESSEL_COMM_CODEC VESSEL_COMM_CODEC_SHA VESSEL_COMM_CODEC_MODE VESSEL_BC_TEACHER VESSEL_LR_FINAL VESSEL_LR_DECAY_DEC VESSEL_ENTROPY_BONUS VESSEL_LOGSTD_MIN VESSEL_NOISE_HOLD
  env | grep '^VESSEL_' | sort > "$O/Q2_env_vessel.txt"
  for c in 64:60 256:40 1024:20 4096:8; do
    IFS=: read -r E W <<< "$c"
    EV="--ckpt $CKPT --arm ON --envs $E --eval_decisions 300 --burnin 100 --drain 0 --seed 999"
    mark "Q2_curve_E$E 시작"
    "$PY" -u "$WP" --mode eval --exit --skip 10 --win "$W" --ops_win 2 --out "$O/Q2_curve_E$E" -- eval/eval_ckpt.py $EV > "$O/Q2_curve_E$E.log" 2>&1
    mark "Q2_curve_E$E 끝 rc=$?"
    mark "Q2_main_E$E 시작"
    "$PY" -u "$WP" --mode eval --exit --skip 10 --win "$W" --ops_win 2 --out "$O/Q2_main_E$E" -- "$SCR" --py_root "$CLONE/Python" \
      --policy learned --mean_action -- $EV > "$O/Q2_main_E$E.log" 2>&1
    mark "Q2_main_E$E 끝 rc=$?"
  done )

# ── Q3: 파일럿 준비 — 5 update, W1(계측 없음 grad step)·W2(단계별) 창, profiler 없음 ──
( train_env
  for c in B:128:32:8192:4 Be2:128:32:8192:2 D:1024:16:16384:4; do
    IFS=: read -r t E T MB EP <<< "$c"
    mark "Q3_$t 시작"
    VESSEL_TIMING=1 VESSEL_N_EPOCH=$EP VESSEL_MINIBATCH_SIZE=$MB "$PY" -u "$WP" --mode train --noprof --win 64 --out "$O/Q3_$t" -- vessel_gym_train.py $TA \
      --envs "$E" --rollout "$T" --steps $(( 5 * E * 16 * T )) --save "$TMPD/q3_$t.pt" --csv "$TMPD/q3_$t.csv" > "$O/Q3_$t.log" 2>&1
    mark "Q3_$t 끝 rc=$?"
  done )

mark "끝"
kill $SMI 2>/dev/null; sleep 1
"$PY" "$HERE/report_quick.py" "$O" > "$O/_report.md" 2> "$O/_report.err"
echo "끝 — $O/_report.md"
