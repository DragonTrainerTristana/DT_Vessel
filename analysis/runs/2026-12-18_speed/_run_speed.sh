#!/bin/bash
# 2026-12-18 속도 측정 A·B — 결과가 안 바뀌는 측정만(학습·평가 코드 수정 없음, 저자 지시 '1번과 2번 둘 다').
# Windows DESKTOP Git Bash, 학습·평가가 안 돌 때 한 줄:
#   bash ~/Dropbox/Private_Paper_Project/0702_NewVessel/runs/2026-12-18_speed/_run_speed.sh
# env(없으면 기본): VESSEL_SPEED_CLONE(/c/work/DT_Vessel_v3) · VESSEL_PY · VESSEL_CKPT_DIR
#   VESSEL_SPEED_FULL4096=1 → B2 4096 env 정식 평가도(약 1.5–2.5 h 추가, 기본 끔 — 처리량 탐침은 항상 돎)
# 하는 일(GPU 1장, 약 1–1.5 h):
#   A  학습 10 update = qr_ trunk 와 같은 env·인자(시드 43, 처음부터, 체크포인트는 클론 _speed_tmp) + VESSEL_TIMING=1 + speed_profile train
#   A3 nvidia-smi 0.5 s 기록(전 구간) + 구간 표식 phases.txt
#   B1 평가 창 profile(qr_off_s43, env 256) — burn-in 창 vs 평가 창
#   B2 처리량 탐침 env 256·1024·4096 + 정식 평가(곡선 인자) 256 두 번·1024 → 지표 글자 비교
#   B3 qr·qr2·qr3 평가 결과 원본 파일 수정 시각(동시 실행 겹침)
# 결과 = 이 폴더 out/ (작은 텍스트만) → 끝에 out/_report.md
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
CLONE=${VESSEL_SPEED_CLONE:-/c/work/DT_Vessel_v3}
PY=${VESSEL_PY:-$HOME/anaconda3/envs/mltest/python.exe}
CK=${VESSEL_CKPT_DIR:-$HOME/VESSEL_checkpoints/comm_intent}
CKPT=$CK/qr_off_s43.pt
O=$HERE/out; TMPD=$CLONE/Python/_speed_tmp; WP=$HERE/speed_profile.py
QR=$HERE/../2026-10-02_fig1/out/qr

_busy=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Select-Object -ExpandProperty CommandLine" 2>/dev/null | grep -c "vessel_gym_train\|eval_ckpt\|dagger_init\|comm_codec")
[ "${_busy:-0}" -eq 0 ] || { echo "★멈춤: 학습·평가 python ${_busy}개 도는 중 — 측정이 섞임. 끝난 뒤 실행"; exit 1; }
[ -x "$PY" ] || { echo "★멈춤: python 없음($PY) — VESSEL_PY 로 줄 것"; exit 1; }
[ -f "$CLONE/Python/vessel_gym_train.py" ] || { echo "★멈춤: 클론 없음($CLONE) — VESSEL_SPEED_CLONE 로 줄 것"; exit 1; }
[ -f "$CKPT" ] || { echo "★멈춤: $CKPT 없음"; exit 1; }
[ -e "$O" ] && { echo "★멈춤: $O 가 이미 있음 — 옮기거나 지운 뒤 다시"; exit 1; }
mkdir -p "$O" "$TMPD"
mark() { echo "$(date '+%Y/%m/%d %H:%M:%S.%3N') $*" | tee -a "$O/phases.txt"; }

{ echo "host=$(hostname) start=$(date '+%F %T')"
  echo "clone=$CLONE HEAD=$(git -C "$CLONE" rev-parse HEAD) tracked_changes=$(git -C "$CLONE" status --short --untracked-files=no | wc -l)"
  "$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(0))"
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader
  echo "ckpt=$CKPT sha256=$(sha256sum "$CKPT" | cut -c1-12)"
} > "$O/env.txt" 2>&1
cat "$O/env.txt"

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm \
  --format=csv,noheader,nounits -lms 500 > "$O/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

cd "$CLONE/Python" || exit 1
export PYTHONIOENCODING=utf-8
# ── qr_ trunk env 그대로: _run_f.sh 배치 export + VESSEL_F_REWARD_RANGE=56 + VESSEL_F_EXTRA_ENV(qr _batch_env.txt) + IMIT=0 + ENV_ARPA, 그 뒤 common_env ──
export VESSEL_COMM_EXT=1 VESSEL_DYN_PROFILE=imo VESSEL_OBSTACLES=none VESSEL_CROSSING=0 VESSEL_BRANCH_WARMUP=2400
export VESSEL_RUN_PREFIX=spd_ VESSEL_ROLE_PROMISE_PEN=20 VESSEL_COLREGS_FAR_RANGE=0 VESSEL_COLREGS_FAR_MODE=full
export VESSEL_ROLE_JUDGE=v2 VESSEL_FORWARD_COEF=0 VESSEL_TIME_PENALTY=0.035 VESSEL_RISK_DCPA_GATE_M=48
export VESSEL_ACTION_MODE=course VESSEL_ROLE_V2_PRIMARY=cum VESSEL_ROLE_V2_RES_F6=1 VESSEL_REWARD_RANGE=56
export VESSEL_ENTROPY_BONUS=0 VESSEL_LOGSTD_MIN=-3.0 VESSEL_LOGSTD_INIT0=-2.0 VESSEL_GRAD_TELEMETRY=1
export VESSEL_USE_COMM=1 VESSEL_MSG_DIM=6 VESSEL_COMM_LATENT=0.0 VESSEL_AUX_LOSS_SCALE=0.0 VESSEL_COMM_FIELDS=state VESSEL_PARTNER_RANGE=56
export VESSEL_CKPT_DIR=$CK VESSEL_OUT_DIR=$TMPD
source ./common_env.sh && common_env
env | grep '^VESSEL_' | sort > "$O/env_vessel.txt"

# ── A: 학습 10 update (W1·W2·W3 = update 2·3·4, TIMING 줄 2개 중 두 번째가 창 영향 없는 값) ──
mark "A_train 시작"
VESSEL_TIMING=1 "$PY" -u "$WP" --mode train --win 128 --out "$O/A_train" -- vessel_gym_train.py --arm ON --steps 655360 \
  --comm_on_at 0 --envs 128 --vessels 16 --rollout 32 --ring 1.0 --crossing 0 --max_partners 8 --seed 43 \
  --save "$TMPD/spd_trunk_s43.pt" --csv "$TMPD/spd_trunk_s43.csv" > "$O/A_train.log" 2>&1
mark "A_train 끝 rc=$?"
H='^\[(version|sim|clip|label-fix|comm)\]'
if [ -f "$QR/qr_trunk_d6_s43.log" ]; then   # env 가 qr_ trunk 와 같은지: 헤더 + 첫 update 의 grad·ppo 줄
  { diff <(grep -E "$H" "$QR/qr_trunk_d6_s43.log") <(grep -E "$H" "$O/A_train.log") && echo "헤더 같음"
    diff <(grep -E '^\[(grad|ppo)\] upd=0 ' "$QR/qr_trunk_d6_s43.log") <(grep -E '^\[(grad|ppo)\] upd=0 ' "$O/A_train.log") && echo "upd=0 grad·ppo 줄 같음"
  } > "$O/A_vs_qr_trunk.txt" 2>&1
fi

# ── B1: 평가 profile — burn-in 창 [100,150) · 평가 창 [400,450) (profiler 이벤트 수 때문에 50 결정) ──
mark "B1_eval_prof 시작"
"$PY" -u "$WP" --mode eval --skip 100 --win 50 --out "$O/B1_eval_prof" -- eval/eval_ckpt.py --ckpt "$CKPT" --arm ON \
  --envs 256 --eval_decisions 400 --burnin 300 --drain 0 --seed 999 > "$O/B1_eval_prof.log" 2>&1
mark "B1_eval_prof 끝 rc=$?"

# ── B2: 처리량 탐침(창 뒤 바로 종료) ──
for E in 256 1024 4096; do
  mark "B2_probe_E$E 시작"
  "$PY" -u "$WP" --mode eval --noprof --skip 50 --win 100 --out "$O/B2_probe_E$E" -- eval/eval_ckpt.py --ckpt "$CKPT" --arm ON \
    --envs $E --eval_decisions 300 --burnin 200 --drain 0 --seed 999 > "$O/B2_probe_E$E.log" 2>&1
  mark "B2_probe_E$E 끝 rc=$?"
done

# ── B2: 정식 평가(곡선 단계와 같은 인자), env 수만 바꿈 ──
run_full() {   # run_full <tag> <envs>
  mark "B2_full_$1 시작"; local t0; t0=$(date +%s)
  "$PY" -u eval/eval_ckpt.py --ckpt "$CKPT" --arm ON --envs "$2" --eval_decisions 3000 --burnin 2400 --drain 3000 --seed 999 \
    > "$O/B2_full_$1.txt" 2>&1
  local rc=$?
  echo "$1 envs=$2 rc=$rc wall_s=$(( $(date +%s) - t0 ))" >> "$O/B2_full_times.txt"
  mark "B2_full_$1 끝 rc=$rc"
}
run_full E256a 256
run_full E256b 256
run_full E1024 1024
[ "${VESSEL_SPEED_FULL4096:-0}" = 1 ] && run_full E4096 4096

# ── B3: 원본 평가 파일 끝난 시각(cp 사본이 아닌 클론 쪽 원본) ──
for r in qr qr2 qr3; do
  d=$CLONE/Python/_repro_out_$r; [ -d "$d" ] || continue
  for f in "$d"/curve_*.txt "$d"/lr*_*.txt; do [ -f "$f" ] && echo "$r $(date -r "$f" '+%F %T') $(basename "$f")"; done
done | sort -k2,3 > "$O/B3_mtimes.txt"

mark "끝"
kill $SMI 2>/dev/null; sleep 1
"$PY" "$HERE/report_speed.py" "$O" > "$O/_report.md" 2> "$O/_report.err"
echo "끝 — $O/_report.md"
