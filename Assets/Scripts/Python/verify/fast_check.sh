#!/bin/bash
# fast_check.sh — VESSEL_FAST=1 을 켜도 이 GPU 에서 결과가 똑같은가 (2026-12-31). 학습·평가가 안 돌 때 Git Bash 한 줄, 약 3분(추정):
#   bash /c/work/DT_Vessel_v3/Python/verify/fast_check.sh
# qr_ 배치(시드 43) 설정 그대로, 끔/켬을 같은 명령으로 돌려 비교. 결정론 커널(fast_check.py run).
#   1 레이더: 배를 가까이 모은 장면   2 통신 없는 배 학습 1 update(환경 32개로 줄임)   3 두 배의 짧은 평가
#   4 통신 배 학습 1 update 를 실제 크기로 하나씩 → 시간·GPU 메모리도 잼
# 결과 = 화면 + 아래 OUT/_report.md. 기준은 fast_check.py 머리말에 고정. 모델 파일(CK)은 읽기만 함
set -u
cd "$(dirname "$0")/.." || exit 1
CK=${VESSEL_CKPT_DIR:-$HOME/VESSEL_checkpoints/comm_intent}
PY=${VESSEL_PY:-}
[ -n "$PY" ] || for p in "$HOME/AppData/Local/Programs/Python/Python310/python.exe" "$HOME/anaconda3/envs/mltest/python.exe"; do
  [ -x "$p" ] && { PY=$p; break; }
done
# 크기(Mac 에서 스크립트만 시험할 때 줄임)
AT=${CHK_AT:-9043968}; EN=${CHK_ENVS:-128}; SM=${CHK_SMALL:-32}; WU=${CHK_WU:-200}; EE=${CHK_EENVS:-64}; EB=${CHK_EBURN:-100}; ED=${CHK_EDEC:-250}
OUT=$PWD/_fast_check_out/$(date '+%m%d_%H%M%S'); SCR=runs_fig1/2026-10-01_scripted/eval_scripted.py; TRUNK=$CK/qr_trunk_d6_s43.pt
stop() { echo "★멈춤: $*"; exit 1; }

_busy=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine" 2>/dev/null \
  | grep -c "vessel_gym_train\|eval_ckpt\|eval_scripted\|dagger_init\|comm_codec\|eval_mean")
[ "${_busy:-0}" -eq 0 ] || stop "학습·평가 python ${_busy}개 도는 중 — 그것들은 그대로 두고 이 스크립트만 끝냄"
[ -x "$PY" ] || stop "python 없음($PY) — VESSEL_PY=<python.exe 경로> 를 앞에 붙일 것"
for f in "$TRUNK" "$CK/qr_off_s43.pt" "$CK/qr_comm_s43.pt" "$SCR"; do [ -f "$f" ] || stop "파일 없음 $f"; done
CC=_repro_out_qr/_codec_choice.txt
CF=$(sed -n 's/^CODEC_s43=\([^ ]*\) .*/\1/p' "$CC" 2>/dev/null); SH=$(sed -n 's/^CODEC_s43=.* SHA=\([0-9a-f]*\).*$/\1/p' "$CC" 2>/dev/null)
[ -n "$CF" ] && [ -n "$SH" ] && [ -f "$CF" ] || stop "통신 배 코덱 없음($CC)"
mkdir -p "$OUT" || exit 1
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

# ── env = _run_f.sh 의 qr_ 배치(보상 반경 56 · 추가 토글 4개) 그대로 ──
source ./common_env.sh && common_env
export VESSEL_COMM_EXT=1 VESSEL_DYN_PROFILE=imo VESSEL_OBSTACLES=none VESSEL_CROSSING=0 VESSEL_BRANCH_WARMUP=2400
export VESSEL_RUN_PREFIX=chk_ VESSEL_ROLE_PROMISE_PEN=20 VESSEL_COLREGS_FAR_RANGE=0 VESSEL_COLREGS_FAR_MODE=full
export VESSEL_ROLE_JUDGE=v2 VESSEL_FORWARD_COEF=0 VESSEL_TIME_PENALTY=0.035 VESSEL_RISK_DCPA_GATE_M=48
export VESSEL_ACTION_MODE=course VESSEL_ROLE_V2_PRIMARY=cum VESSEL_ROLE_V2_RES_F6=1 VESSEL_REWARD_RANGE=56
export VESSEL_USE_COMM=1 VESSEL_MSG_DIM=6 VESSEL_COMM_LATENT=0.0 VESSEL_AUX_LOSS_SCALE=0.0 VESSEL_CKPT_DIR=$CK VESSEL_OUT_DIR=$OUT
unset VESSEL_BC_TEACHER VESSEL_BC_COEF VESSEL_BC_DECAY_DEC VESSEL_LR_FINAL VESSEL_LR_DECAY_DEC VESSEL_NOISE_HOLD VESSEL_FAST \
      VESSEL_GRAD_TELEMETRY_DEFER VESSEL_VALIDATE_ARGS VESSEL_ENTROPY_BONUS VESSEL_LOGSTD_MIN VESSEL_LOGSTD_INIT0 VESSEL_GRAD_TELEMETRY
arm() {   # 배 하나의 설정
  if [ "$1" = comm ]; then
    export VESSEL_COMM_FIELDS=intent VESSEL_PARTNER_RANGE=300 VESSEL_COMM_CODEC="$CF" VESSEL_COMM_CODEC_SHA=$SH VESSEL_COMM_CODEC_MODE=decode
  else
    unset VESSEL_COMM_CODEC VESSEL_COMM_CODEC_SHA VESSEL_COMM_CODEC_MODE
    export VESSEL_COMM_FIELDS=state VESSEL_PARTNER_RANGE=56
  fi
}
one() {   # one <로그 이름> <0|1> <건너뛸 걸음> <스크립트> <인자...>   인자 속 @ = 출력 경로
  local f=$OUT/$1 v=$2; shift 2
  VESSEL_FAST=$v "$PY" -u verify/fast_check.py run "${@//@/$f}" > "$f.log" 2>&1 || { echo "★실패 $(basename "$f")"; tail -3 "$f.log"; }
}
train() {   # train <off|comm> <환경 수> <로그 꼬리> <0|1>
  export VESSEL_ENTROPY_BONUS=0 VESSEL_LOGSTD_MIN=-3.0 VESSEL_LOGSTD_INIT0=-2.0 VESSEL_GRAD_TELEMETRY=1
  arm "$1"
  one "train_$1_$3" "$4" "$WU" vessel_gym_train.py --arm ON --resume "$TRUNK" --resume_at "$AT" --comm_on_at "$AT" --resume_warmup "$WU" \
    --steps $((AT + $2 * 16 * 32)) --envs "$2" --vessels 16 --rollout 32 --ring 1.0 --crossing 0 --max_partners 8 --seed 43 --save @.pt --csv @.csv
}
evl() {   # evl <off|comm> <로그 꼬리> <0|1>
  arm "$1"
  one "eval_$1_$2" "$3" "$EB" "$SCR" --py_root "$PWD" --policy learned --mean_action -- \
    --ckpt "$CK/qr_$1_s43.pt" --arm ON --envs "$EE" --eval_decisions "$ED" --burnin "$EB" --seed 999
}

T0=$(date +%s); say() { echo "[$(( $(date +%s) - T0 ))초] $*"; }
echo "코드 $(git log -1 --format='%h %cs' 2>/dev/null) · 고친 파일 $(git status --short --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')개 · $(date '+%F %T')" | tee "$OUT/_report.md"
say "1·2 레이더 장면 + 통신 없는 배 학습"
"$PY" -u verify/test_fast_radar.py > "$OUT/radar.log" 2>&1 &
( train off "$SM" 0 0 ) & ( train off "$SM" 1 1 ) & wait
say "3 두 배 평가"
for a in off comm; do for v in 0 1; do ( evl $a $v $v ) & done; done; wait
say "4 통신 배 학습(실제 크기, 끔 → 켬 차례로)"
( train comm "$EN" 0 0 ); ( train comm "$EN" 1 1 )
if ! "$PY" verify/fast_check.py report "$OUT" > "$OUT/_first.txt" 2>&1; then      # 다르면 끔을 한 번 더 돌려 GPU 자체의 흔들림인지 가름
  say "다른 것이 있어 끔을 한 번 더 돌림"
  grep -q '^- 통신 없는 배 학습: ★다름' "$OUT/_first.txt" && ( train off "$SM" 0b 0 )
  grep -q '^- 통신 배 학습.*: ★다름' "$OUT/_first.txt" && ( train comm "$EN" 0b 0 )
  grep -q '^- 통신 없는 배 평가: ★다름' "$OUT/_first.txt" && ( evl off 0b 0 )
  grep -q '^- 통신 배 평가: ★다름' "$OUT/_first.txt" && ( evl comm 0b 0 )
fi
"$PY" verify/fast_check.py report "$OUT" 2>&1 | tr -d '\r' | tee -a "$OUT/_report.md"; rc=${PIPESTATUS[0]}
say "끝 — 표와 로그: $OUT"
exit $rc
