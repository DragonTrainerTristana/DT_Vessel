#!/bin/bash
# 2026-12-31 빠른 계산 확인. 학습·평가 코드는 안 바꿈. Windows DESKTOP Git Bash, 학습·평가가 안 돌 때 한 줄:
#   bash ~/Dropbox/Private_Paper_Project/0702_NewVessel/runs/2026-12-31_speed_check/_run_check.sh          대충 시간만(1분 안팎 추정)
#   bash ~/Dropbox/Private_Paper_Project/0702_NewVessel/runs/2026-12-31_speed_check/_run_check.sh full     결과가 똑같은지까지(약 20분 추정)
# 시간만(저자 '대충 시간만 나와서 바로 끝냈으면'): 통신 배로 학습 1번·평가 1번 띄워 지금 ↔ 바꾼 뒤를 번갈아 재고 바로 끝냄 → out_time/_time.md
# full: 통신 없는 배·통신 배 각각 qr_ trunk(시드 43, 9.04M)에서 5 update 를 4번(그대로 · 옛 무전기 끔 · 전부 · 그대로 다시)
#       → 가중치·학습 기록 비트 비교 + 시간 + VRAM. 그다음 주 평가를 짧게 2번씩(그대로 · 전부) → 출력 글자 비교 + 시간
#       결과 = 이 폴더 out/_report.md (Dropbox 로 Mac 에서도 보임). 실행 하나가 10분을 넘으면 그 실행만 끝냄
set -u
MODE=${1:-time}
case $MODE in time) WU=200 BURN=150 OUT=out_time ;; full) WU=800 BURN=200 OUT=out ;; *) echo "쓰는 법: _run_check.sh [full]"; exit 1 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
CLONE=${VESSEL_CHECK_CLONE:-/c/work/DT_Vessel_v3}
CK=${VESSEL_CKPT_DIR:-$HOME/VESSEL_checkpoints/comm_intent}
PY=${VESSEL_PY:-}
[ -n "$PY" ] || for p in "$HOME/AppData/Local/Programs/Python/Python310/python.exe" "$HOME/anaconda3/envs/mltest/python.exe"; do
  [ -x "$p" ] && { PY=$p; break; }
done
# 크기(Mac 에서 스크립트만 시험할 때 줄임)
AT=${CHK_AT:-9043968}; ENVS=${CHK_ENVS:-128}; WU=${CHK_WU:-$WU}
EV="--envs ${CHK_EENVS:-256} --eval_decisions ${CHK_EDEC:-600} --burnin ${CHK_EBURN:-$BURN} --seed 999"
O=$HERE/$OUT; TMPD=$CLONE/Python/_speed_check_tmp/$(date '+%m%d_%H%M%S'); W=$HERE/fast_check.py; LIMIT=600
SCR=$CLONE/Python/runs_fig1/2026-10-01_scripted/eval_scripted.py
TRUNK=$CK/qr_trunk_d6_s43.pt
stop() { echo "★멈춤: $*"; exit 1; }

_busy=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine" 2>/dev/null \
  | grep -c "vessel_gym_train\|eval_ckpt\|eval_scripted\|dagger_init\|comm_codec\|eval_mean")
[ "${_busy:-0}" -eq 0 ] || stop "학습·평가 python ${_busy}개 도는 중 — 그것들은 그대로 두고 이 스크립트만 끝냄"
[ -x "$PY" ] || stop "python 없음($PY) — VESSEL_PY=<python.exe 경로> 를 앞에 붙일 것"
grep -q GRAD_TELEMETRY_DEFER "$CLONE/Python/config.py" 2>/dev/null || stop "클론이 없거나 옛 코드($CLONE) — git pull --ff-only origin feat/fig1-latent 먼저"
for f in "$TRUNK" "$CK/qr_off_s43.pt" "$CK/qr_comm_s43.pt" "$SCR"; do [ -f "$f" ] || stop "파일 없음 $f"; done
CC=$CLONE/Python/_repro_out_qr/_codec_choice.txt
CF=$(sed -n 's/^CODEC_s43=\([^ ]*\) .*/\1/p' "$CC" 2>/dev/null); SH=$(sed -n 's/^CODEC_s43=.* SHA=\([0-9a-f]*\).*$/\1/p' "$CC" 2>/dev/null)
[ -n "$CF" ] && [ -n "$SH" ] && [ -f "$CF" ] || stop "통신 배 코덱 없음($CC)"
[ -e "$O" ] && mv "$O" "$O.$(date '+%m%d_%H%M%S')"      # 전 결과는 이름만 바꿔 남김
mkdir -p "$O" || exit 1
mark() { echo "$(date '+%H:%M:%S') $*" | tee -a "$O/phases.txt"; }
{ echo "- 기계 $(hostname) · 시작 $(date '+%F %T')"
  echo "- 코드 $(git -C "$CLONE" log -1 --format='%h %cs' 2>/dev/null || echo '?') · 고친 파일 $(git -C "$CLONE" status --short --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')개"
  [ "$MODE" = time ] || "$PY" -c "import torch;print('- torch', torch.__version__, '·', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
} | tr -d '\r' > "$O/env.txt"
cat "$O/env.txt"
cd "$CLONE/Python" || exit 1
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

# ── env = _run_f.sh 의 qr_ 배치(보상 반경 56 · 추가 토글 4개) 그대로 ──
source ./common_env.sh && common_env
export VESSEL_COMM_EXT=1 VESSEL_DYN_PROFILE=imo VESSEL_OBSTACLES=none VESSEL_CROSSING=0 VESSEL_BRANCH_WARMUP=2400
export VESSEL_RUN_PREFIX=chk_ VESSEL_ROLE_PROMISE_PEN=20 VESSEL_COLREGS_FAR_RANGE=0 VESSEL_COLREGS_FAR_MODE=full
export VESSEL_ROLE_JUDGE=v2 VESSEL_FORWARD_COEF=0 VESSEL_TIME_PENALTY=0.035 VESSEL_RISK_DCPA_GATE_M=48
export VESSEL_ACTION_MODE=course VESSEL_ROLE_V2_PRIMARY=cum VESSEL_ROLE_V2_RES_F6=1 VESSEL_REWARD_RANGE=56
export VESSEL_USE_COMM=1 VESSEL_MSG_DIM=6 VESSEL_COMM_LATENT=0.0 VESSEL_AUX_LOSS_SCALE=0.0
export VESSEL_CKPT_DIR=$CK VESSEL_OUT_DIR=$TMPD
unset VESSEL_BC_TEACHER VESSEL_BC_COEF VESSEL_BC_DECAY_DEC VESSEL_LR_FINAL VESSEL_LR_DECAY_DEC VESSEL_NOISE_HOLD VESSEL_GRAD_TELEMETRY_DEFER VESSEL_VALIDATE_ARGS
arm_env() {
  if [ "$1" = comm ]; then
    export VESSEL_COMM_FIELDS=intent VESSEL_PARTNER_RANGE=300 VESSEL_COMM_CODEC="$CF" VESSEL_COMM_CODEC_SHA=$SH VESSEL_COMM_CODEC_MODE=decode
  else
    unset VESSEL_COMM_CODEC VESSEL_COMM_CODEC_SHA VESSEL_COMM_CODEC_MODE
    export VESSEL_COMM_FIELDS=state VESSEL_PARTNER_RANGE=56
  fi
}
TA=(--arm ON --resume "$TRUNK" --resume_at "$AT" --comm_on_at "$AT" --resume_warmup "$WU" --steps $(( AT + 5 * ENVS * 16 * 32 ))
    --envs "$ENVS" --vessels 16 --rollout 32 --ring 1.0 --crossing 0 --max_partners 8 --seed 43)
train_env() { export VESSEL_ENTROPY_BONUS=0 VESSEL_LOGSTD_MIN=-3.0 VESSEL_LOGSTD_INIT0=-2.0 VESSEL_GRAD_TELEMETRY=1; }
eval_env() { unset VESSEL_ENTROPY_BONUS VESSEL_LOGSTD_MIN VESSEL_LOGSTD_INIT0 VESSEL_GRAD_TELEMETRY; }

if [ "$MODE" = time ]; then
  t1() {   # t1 <로그> <스크립트> <인자...>
    local lg=$O/$1.log; shift
    "$PY" -u "$W" time 120 "$@" > "$lg" 2>&1 || { tail -5 "$lg"; stop "시간 재기 실패 — $lg"; }
    sed -n 's/^=> //p' "$lg" | tr -d '\r' | tee -a "$O/_time.md"
  }
  arm_env comm
  echo "재는 중(1분 안팎). 지금 → 바꾼 뒤, 통신 배 · 시드 43 · 대충 잰 값" | tee "$O/_time.md"
  train_env; t1 train vessel_gym_train.py "${TA[@]}"
  eval_env; t1 eval "$SCR" --py_root "$PWD" --policy learned --mean_action -- --ckpt "$CK/qr_comm_s43.pt" --arm ON $EV
  cat "$O/train.log" "$O/eval.log" | tr -d '\r' \
    | awk '/^\[time\]/{a+=$3; b+=$4} END{printf "시드 1개 합: 약 %.1f시간 → %.1f시간 (%.1f배 빠름)\n", a, b, a/b}' | tee -a "$O/_time.md"
  exit 0
fi

mkdir -p "$TMPD" || exit 1
go() {   # go <로그 이름> <변형> <스크립트> <인자...>
  local lg=$O/$1.log rc; shift
  "$PY" -u "$W" run "$1" $LIMIT "${@:2}" > "$lg" 2>&1; rc=$?
  mark "$(basename "$lg" .log) 끝 rc=$rc"
  return $rc
}

( train_env; export VESSEL_TIMING=1
  for a in off comm; do
    arm_env $a
    for v in base msg all base2; do
      go "train_${a}_$v" "${v%2}" vessel_gym_train.py "${TA[@]}" \
        --save "$TMPD/${a}_$v.pt" --csv "$TMPD/${a}_$v.csv" || { [ $v = base ] && { tail -5 "$O/train_${a}_$v.log"; exit 1; }; }
    done
  done; true ) || stop "그대로 돌린 학습이 실패 — $O 의 train_*_base.log 확인"
( eval_env
  for a in off comm; do
    arm_env $a
    for v in base all; do
      go "eval_${a}_$v" $v "$SCR" --py_root "$PWD" --policy learned --mean_action -- --ckpt "$CK/qr_${a}_s43.pt" --arm ON $EV
    done
  done )
"$PY" "$W" report "$O" "$TMPD" "$TRUNK" > "$O/_report.md" 2> "$O/_report.err" || { cat "$O/_report.err"; stop "정리 실패"; }
mark "끝"
cat "$O/_report.md"
