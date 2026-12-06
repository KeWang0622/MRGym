#!/bin/bash
# Serve smoke for one 8-GPU node, preemptible: can this open-weight model be served and played through its tools? A
# cheap check to run before a calibration of a model, a server version or a weight variant that has not passed it.
# Stages: node -> install (environment package, server environment) -> download -> per thinking level: serve, then
# SMOKE_N instances x SMOKE_K episodes on each of three short cells -> report.
# The log ends with the line `SERVE SMOKE PASS` (exit 0) or `SERVE SMOKE FAIL <stage>: <reason>` (exit 1), the reason
# with the server's own error text where the server is the cause. The report (serve_smoke_report.json and .txt, written
# in both cases) holds: server version, load time, whether a tool call round-trips, the share of calls taken as written,
# replies cut, tokens per second, peak memory per GPU, pass counts, and what was sent with every request.
#
# A failed smoke leaves no FAILED.txt: correct the profile and start the same RUN_ID again. Every start plays into a
# folder of its own. A smoke that passed has written DONE.txt and does nothing when started again.
#
# ============================== parameters: environment variables (prepend `export NAME=value` lines, or edit here) ==
#   RUN_ID, OUT_URI, REPO_SRC, WORK_ROOT   as in calibrate.sh                               (required)
#   MODEL_PROFILE   a profile of node/models.json; as in calibrate.sh. Without it: MODEL_HF and MODEL_NAME, served the
#                   way the stored runs were (vLLM 0.33.0, the Qwen3 parsers)               (one of the two is required)
#   MODEL_WEIGHTS   weight variant of the profile                                           the profile's default
#   SMOKE_LEVELS    thinking levels to serve and play, in order                             the profile's ("off" and one
#                   level with thinking, or its two lowest levels); without a profile "off medium"
#   SMOKE_CELLS     cells "ID:level ID:level"   "Scanner/FrequencyAdjust-v0:1 Scanner/NoiseSNR-v0:2 Scanner/T2Decay-v0:2"
#   SMOKE_N / SMOKE_K / SMOKE_FIRST_SEED   instances per cell / episodes per instance / first seed    2 / 2 / 8990
#   SMOKE_WRITTEN_MIN   floor of the share of calls taken as written                        0.5
#   CAL_MAX_TOKENS  cap of one reply, reasoning included                                    16384
#   every other variable of calibrate.sh that names the model or the servers (VLLM_TP, VLLM_MAXLEN, SERVE_PORTS,
#   CAL_TEMPERATURE, CAL_PARAMS, NGPUS, HOLD_S, SYNC_EVERY) is read the same way
#   MRGYM_STUB=1    local simulation: no installs of the server, no weights, no GPU; a stand-in server replays control
#                   policies (MODEL_NAME=mix:<p>:<q>) and the log prints the commands a node would run.
#                   SIM_SERVE_ERROR="<text>" makes the first start of the servers fail with that text in the server log.
# =====================================================================================================================
set -uo pipefail
# ---------------------------------------------------------------- bootstrap (the same lines in the three entry scripts)
STUB=${MRGYM_STUB:-0}; HOLD_S=${HOLD_S:-600}; BOOT_PY=${BOOT_PY:-python3}
[ -n "${RUN_ID:-}" ] && [ -n "${OUT_URI:-}" ] && [ -n "${REPO_SRC:-}" ] || { echo "[boot] FATAL: RUN_ID, OUT_URI and REPO_SRC are required"; exit 2; }
echo "[boot] $(date -u +%FT%TZ) host=$(hostname) user=$(id -un 2>/dev/null) run=$RUN_ID stub=$STUB"
# The work disk is named, never chosen: `df -l` lists FUSE mounts as local, and the largest writable mount of a host can be a
# network file system. Environments, weights, Ray and the checkpoints would go there.
disks() {   # what this host has: mount point, file system type, free space; mounts that are no local disk are marked
  df -PT 2>/dev/null | awk 'NR>1 && $5 > 20000000 {printf "[boot]     %-34s %-9s %7d GB free%s\n", $7, $2, $5 / 1048576, ($2 ~ /^(nfs|cifs|smb|fuse|lustre|gpfs|ceph|beegfs|glusterfs|9p|afs)/ ? "   network or FUSE: not a work disk" : ($2 ~ /^(tmpfs|devtmpfs|ramfs)/ ? "   memory" : ""))}'
}
if [ -z "${WORK_ROOT:-}" ]; then
  echo "[boot] FATAL: WORK_ROOT is not set. Name a folder on a local disk of this node (WORK_ROOT=/path): nothing is chosen for you. This host has:"; disks; exit 2
fi
ROOT=$WORK_ROOT; mkdir -p "$ROOT" 2>/dev/null; ROOT_FS=$(df -PT "$ROOT" 2>/dev/null | awk 'NR==2 {print $2}')
case "$ROOT_FS" in
  nfs*|cifs*|smb*|fuse*|lustre*|gpfs*|ceph*|beegfs*|glusterfs*|9p*|afs*)
    if [ "$STUB" = 1 ]; then echo "[boot] WARNING: WORK_ROOT=$ROOT is on a network or FUSE file system ($ROOT_FS); accepted for a simulation only"
    else echo "[boot] FATAL: WORK_ROOT=$ROOT is on a network or FUSE file system ($ROOT_FS), not on a local disk of this node. This host has:"; disks; exit 2; fi ;;
esac
W=$ROOT/job_$RUN_ID
mkdir -p "$W/out" "$W/src" "$W/models" || { echo "[boot] FATAL: cannot create $W"; sleep "$HOLD_S"; exit 1; }
cd "$W" || exit 1
if [ "$STUB" != 1 ]; then    # boto3 for the uploads and uv for the environments, into the image's interpreter
  "$BOOT_PY" -c "import boto3" 2>/dev/null && "$BOOT_PY" -m uv --version >/dev/null 2>&1 || "$BOOT_PY" -m pip install -q boto3 uv 2>&1 | tail -1 \
    || "$BOOT_PY" -m pip install -q --break-system-packages boto3 uv 2>&1 | tail -1
  "$BOOT_PY" -c "import boto3" || { echo "[boot] FATAL: boto3 unavailable"; sleep "$HOLD_S"; exit 1; }
fi
s3get() { "$BOOT_PY" -c 'import boto3, sys; b, _, k = sys.argv[1][5:].partition("/"); boto3.client("s3").download_file(b, k, sys.argv[2])' "$1" "$2"; }
if [ -d "$REPO_SRC" ]; then REPO=$(cd "$REPO_SRC" && pwd)          # a checkout on this machine: used in place
else
  REPO=$W/src/repo
  if [ ! -f "$REPO/integrations/verl/node/lib.sh" ]; then
    rm -rf "$REPO"; mkdir -p "$REPO"
    case "$REPO_SRC" in
      s3://*)  s3get "$REPO_SRC" "$W/src/repo.tar.gz" && tar --no-same-owner -xzf "$W/src/repo.tar.gz" -C "$REPO" --strip-components="${REPO_STRIP:-0}" ;;
      git+*)   u=${REPO_SRC#git+}; git clone -q "${u%@*}" "$REPO" && git -C "$REPO" checkout -q "${u##*@}" ;;
      *)       tar --no-same-owner -xzf "$REPO_SRC" -C "$REPO" --strip-components="${REPO_STRIP:-0}" ;;
    esac || { echo "[boot] FATAL: cannot get the repository from $REPO_SRC"; sleep "$HOLD_S"; exit 1; }
  fi
fi
[ -f "$REPO/integrations/verl/node/lib.sh" ] || { echo "[boot] FATAL: no integrations/verl/node/lib.sh under $REPO"; sleep "$HOLD_S"; exit 1; }
# shellcheck source=/dev/null
source "$REPO/integrations/verl/node/lib.sh"
# ---------------------------------------------------------------- end of bootstrap
load_profile
: "${MODEL_HF:?}" "${MODEL_NAME:?}"
SMOKE_CELLS=${SMOKE_CELLS:-Scanner/FrequencyAdjust-v0:1 Scanner/NoiseSNR-v0:2 Scanner/T2Decay-v0:2}
SMOKE_N=${SMOKE_N:-2}; SMOKE_K=${SMOKE_K:-2}; SMOKE_FIRST_SEED=${SMOKE_FIRST_SEED:-8990}; SMOKE_LEVELS=${SMOKE_LEVELS:-off medium}
CAL_MAX_TOKENS=${CAL_MAX_TOKENS:-16384}; SMOKE_LAST_SEED=$((SMOKE_FIRST_SEED + SMOKE_N - 1))
STAGE=start

report() {  # report <verdict>: serve_smoke_report.json and .txt from what exists, uploaded; the text is printed
  "$BOOT_PY" "$ADAPTER/mrgym_verl/servesmoke.py" report --work "$W" --verdict "$1" --set "profile=${MODEL_PROFILE:-}" --set "model_hf=$MODEL_HF" \
      --set "model_name=$MODEL_NAME" --set "weights=${PROFILE_WEIGHTS:-}" --set "servers=$(echo "${SERVE_PORTS:-8000 8001}" | wc -w)" --set "tensor_parallel=${VLLM_TP:-4}" \
      --set "max_model_len=${VLLM_MAXLEN:-262144}" --set "run_id=$RUN_ID" --set "stub=$STUB" --set "attempt=${ATTEMPT:-}" | tee "$W/out/serve_smoke_report.txt"
  local f; for f in serve_smoke_report.json serve_smoke_report.txt gpu_mem_peak.txt; do [ -f "$W/out/$f" ] && st put "$W/out/$f" "$SR/$f" >/dev/null 2>&1; done
  return 0
}
fail() {  # the smoke's own: the verdict line, the report, every log; no FAILED.txt, so that the same RUN_ID can be started again
  local why="$STAGE: $1"
  serve_stop 2>/dev/null
  report "FAIL $why" | sed '$d'
  echo "SERVE SMOKE FAIL $why"
  mark "smoke failed at $STAGE; no failure marker is written: correct the cause and start RUN_ID=$RUN_ID again"; upload_logs
  [ "$HOLD_S" = 0 ] || log "holding for ${HOLD_S} s"; sleep "$HOLD_S"
  stop_bg; exit 1
}
stage() { STAGE=$1; echo; log "=== SERVE SMOKE $1 ==="; mark "stage $1"; }
smoke_serve() {  # start the servers of the current level; SERVE_S = seconds it took
  local t0; t0=$(date +%s)
  if [ "$STUB" = 1 ] && [ -n "${SIM_SERVE_ERROR:-}" ]; then   # a planted failure, as a server that dies at start writes it
    printf 'INFO starting the server\nTraceback (most recent call last):\n  File "serve.py", line 1, in <module>\n%s\n' "$SIM_SERVE_ERROR" > "$W/out/vllm_${PORTS[0]:-8000}.log"
    return 1
  fi
  serve_start "$MODEL_NAME" "$SMOKE_CELLS" "train:$SMOKE_FIRST_SEED-$SMOKE_LAST_SEED" || return 1
  SERVE_S=$(( $(date +%s) - t0 ))
}

start_run
stage node; need_gpus
stage install; env_venv; vllm_venv
stage download; get_model "$MODEL_HF"
gpu_mem_watch
ATTEMPT=$(date -u +%Y%m%dT%H%M%SZ); PLAY=$W/smoke/$ATTEMPT; SERVED=__nothing__

for level in $SMOKE_LEVELS; do
  stage "serve[$level]"
  if [ -n "${MODEL_PROFILE:-}" ]; then profile_level "$level"; else REASONING=$level; fi
  WANT="${SERVE_TEMPLATE_KW-$REASONING}"                   # what the servers must have been started with for this level
  if [ "$WANT" != "$SERVED" ]; then                       # a level that differs only in a field of the request keeps the servers
    serve_stop
    smoke_serve || fail "the servers did not start: $("$BOOT_PY" "$ADAPTER/mrgym_verl/servesmoke.py" error --work "$W")"
    SERVED=$WANT
  fi
  stage "play[$level]"
  i=0
  for cell in $SMOKE_CELLS; do
    port=${PORTS[$(( i % ${#PORTS[@]} ))]}; i=$((i + 1))
    "$PYBIN" -m mrgym.cli run-agent --env "${cell%%:*}" --levels "${cell##*:}" --seeds "$SMOKE_FIRST_SEED-$SMOKE_LAST_SEED" --episodes "$SMOKE_K" \
        --model "$MODEL_NAME" --base-url "http://127.0.0.1:$port/v1" --temperature "${CAL_TEMPERATURE:-1.0}" ${CAL_PARAMS:+--params "$CAL_PARAMS"} \
        --max-tokens "$CAL_MAX_TOKENS" --workers "${SMOKE_WORKERS:-4}" --max-retries 1 --out "$PLAY/$level" >> "$W/out/smoke_play_$level.log" 2>&1
    log "$cell on port $port: $(tail -n 2 "$W/out/smoke_play_$level.log" | head -n 1)"
  done
  "$BOOT_PY" "$ADAPTER/mrgym_verl/servesmoke.py" level --records "$PLAY/$level" --level "$level" --out "$W/out/smoke_level_$level.json" \
      --written-min "${SMOKE_WRITTEN_MIN:-0.5}" --set "attempt=$ATTEMPT" --set "template_kwargs=${SERVE_TEMPLATE_KW-}" --set "serve_seconds=${SERVE_S:-}" \
      --set "serve_status=$(grep -E '^(ready|loaded in) ' "$W/out/serve.status" 2>/dev/null | cut -d' ' -f1-4 | tr '\n' ' ' | sed 's/ $//')" > "$W/out/smoke_verdict_$level.txt"
  RC=$?; cat "$W/out/smoke_verdict_$level.txt"
  [ $RC = 0 ] || fail "$(sed 's/^FAIL //' "$W/out/smoke_verdict_$level.txt")"
done
serve_stop
stage report
report PASS | sed '$d'
st up "$W/smoke/$ATTEMPT" "$SR/episodes/$ATTEMPT" >/dev/null 2>&1
echo "SERVE SMOKE PASS"
finish "SERVE SMOKE PASS: $MODEL_NAME, thinking levels $SMOKE_LEVELS, $(echo "$SMOKE_CELLS" | wc -w) cell(s) x $SMOKE_N x $SMOKE_K episodes each"
