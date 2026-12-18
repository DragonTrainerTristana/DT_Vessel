#!/bin/bash
# 2026-12-18 B4 — 본평가 집계 방식(창 안 시작 + drain 끝까지) 검토 자료. 학습·평가 코드 안 바꿈, 판정·그림 안 바꿈(저자 요청 2번, '지금은 바꾸지 말 것').
# Windows DESKTOP Git Bash, _run_speed.sh 가 끝난 뒤(또는 안 돌 때) 한 줄:
#   bash ~/Dropbox/Private_Paper_Project/0702_NewVessel/runs/2026-12-18_speed/_run_eplog.sh
# 하는 일(GPU 1장, 약 1 h): qr_ s43 off·comm 끝 모델을 주 평가(lrm) 명령 그대로 + --drain 4500(최대 에피소드 길이 = 시간초과 4500)으로 1번씩.
#   eplog.py 가 끝난 에피소드마다 (배, 시작, 끝, 결과)를 적음 → eplog_bias.py 가 창 길이 W · drain 상한 D 별 집계를 같은 실행에서 흉내 냄
#   (eval_ckpt 의 counted 게이트·drain 규칙 그대로, Mac 작은 실행에서 평가 출력 에피소드 수·비율과 같음 확인).
# 다른 학습·평가 python 이 돌거나 _run_speed.sh 가 안 끝났으면 이 스크립트만 끝남(다른 프로세스 안 건드림).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
CLONE=${VESSEL_SPEED_CLONE:-/c/work/DT_Vessel_v3}
PY=${VESSEL_PY:-$HOME/anaconda3/envs/mltest/python.exe}
CK=${VESSEL_CKPT_DIR:-$HOME/VESSEL_checkpoints/comm_intent}
O=$HERE/out_eplog
SCR=$CLONE/Python/runs_fig1/2026-10-01_scripted/eval_scripted.py
CODEC=$CLONE/Python/_repro_out_qr/_codec_choice.txt

_busy=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine" 2>/dev/null \
  | grep -c "vessel_gym_train\|eval_ckpt\|eval_scripted\|dagger_init\|comm_codec\|eval_mean")
[ "${_busy:-0}" -eq 0 ] || { echo "★멈춤: 학습·평가 python ${_busy}개 도는 중 — 그것들은 그대로 두고 이 스크립트만 끝냄"; exit 1; }
if [ -f "$HERE/out/phases.txt" ] && ! grep -q " 끝$" "$HERE/out/phases.txt"; then
  echo "★멈춤: _run_speed.sh 가 안 끝남(out/phases.txt 에 '끝' 없음) — 끝난 뒤 다시"; exit 1; fi
[ -x "$PY" ] && [ -f "$SCR" ] || { echo "★멈춤: python($PY) 또는 $SCR 없음"; exit 1; }
[ -e "$O" ] && { echo "★멈춤: $O 가 이미 있음 — 옮기거나 지운 뒤 다시"; exit 1; }
mkdir -p "$O"
cd "$CLONE/Python" || exit 1
export PYTHONIOENCODING=utf-8
# ── 주 평가 env = lrm_eval.sh 와 같음(qr_: 위험 비용 56 m) ──
source ./common_env.sh && common_env
export VESSEL_COMM_EXT=1 VESSEL_DYN_PROFILE=imo VESSEL_OBSTACLES=none VESSEL_CROSSING=0 VESSEL_CKPT_DIR=$CK
export VESSEL_ROLE_PROMISE_PEN=20 VESSEL_COLREGS_FAR_RANGE=0 VESSEL_COLREGS_FAR_MODE=full
export VESSEL_ROLE_JUDGE=v2 VESSEL_FORWARD_COEF=0 VESSEL_TIME_PENALTY=0.035 VESSEL_RISK_DCPA_GATE_M=48 VESSEL_ACTION_MODE=course
export VESSEL_ROLE_V2_PRIMARY=cum VESSEL_ROLE_V2_RES_F6=1 VESSEL_REWARD_RANGE=56
unset VESSEL_BC_TEACHER VESSEL_BC_COEF VESSEL_BC_DECAY_DEC VESSEL_LOGSTD_INIT0 VESSEL_LR_FINAL VESSEL_LR_DECAY_DEC VESSEL_ENTROPY_BONUS VESSEL_LOGSTD_MIN VESSEL_NOISE_HOLD
{ echo "host=$(hostname) start=$(date '+%F %T') HEAD=$(git -C "$CLONE" rev-parse --short HEAD)"; env | grep '^VESSEL_' | sort; } > "$O/env.txt"
for a in off comm; do
  ( unset VESSEL_COMM_CODEC VESSEL_COMM_CODEC_SHA VESSEL_COMM_CODEC_MODE
    export VESSEL_USE_COMM=1 VESSEL_MSG_DIM=6 VESSEL_COMM_LATENT=0.0 VESSEL_AUX_LOSS_SCALE=0.0
    if [ $a = comm ]; then
      cf=$(sed -n "s/^CODEC_s43=\([^ ]*\) .*/\1/p" "$CODEC" 2>/dev/null); sh=$(sed -n "s/^CODEC_s43=.* SHA=\([0-9a-f]*\)$/\1/p" "$CODEC" 2>/dev/null)
      [ -n "$cf" ] && [ -n "$sh" ] || { echo "comm 건너뜀: 코덱 경로·SHA 없음($CODEC)"; exit 0; }
      export VESSEL_COMM_FIELDS=intent VESSEL_PARTNER_RANGE=300 VESSEL_COMM_CODEC="$cf" VESSEL_COMM_CODEC_SHA=$sh VESSEL_COMM_CODEC_MODE=decode
    else
      export VESSEL_COMM_FIELDS=state VESSEL_PARTNER_RANGE=56
    fi
    echo "$(date '+%F %T') $a 시작"
    "$PY" -u "$HERE/eplog.py" --out "$O/eplog_$a.csv" -- "$SCR" --py_root "$CLONE/Python" --policy learned --mean_action -- \
      --ckpt "$CK/qr_${a}_s43.pt" --arm ON --envs 256 --eval_decisions 10000 --burnin 2400 --drain 4500 --seed 999 > "$O/lrm_drain_$a.txt" 2>&1
    echo "$(date '+%F %T') $a 끝 rc=$?" )
done | tee "$O/_log.txt"
{ echo "# B4 본평가 집계 방식 — 창 안 시작 + drain (qr_ s43 끝 모델, 평균 행동, env 256, burn-in 2400, 창 10000, drain 4500)"
  for a in off comm; do [ -f "$O/eplog_$a.csv" ] && "$PY" "$HERE/eplog_bias.py" "$O/eplog_$a.csv" 2400 10000 "$a"; done
} > "$O/_report.md" 2>&1
echo "끝 — $O/_report.md"
