#!/bin/bash
# Shared functions of the node entry scripts (calibrate.sh, train_smoke.sh, train.sh). Sourced after their bootstrap
# block, which has set: W (work folder), REPO (the unpacked repository), RUN_ID, OUT_URI, STUB, HOLD_S, BOOT_PY.
#
# Everything a job writes for others goes under $SR = $OUT_URI/runs/$RUN_ID (an s3:// prefix on a node, a directory in
# the local simulation; integrations/verl/mrgym_verl/store.py handles both). Nothing is ever deleted there.
#
# Lessons kept from earlier jobs:
#   * virtual environments are built with uv-managed CPython only (the image's python has no Python.h);
#   * uv is called through a link to the real uv executable (uv.find_uv_bin()), never as `python -m uv`: inside an
#     activated environment `python` is that environment's interpreter, which has no uv module, and
#     `python -m uv pip install` installs into the interpreter that launched it;
#   * a run id that finished or failed is never started again; a preempted one (no marker) continues.

SR=${OUT_URI%/}/runs/$RUN_ID
ADAPTER=$REPO/integrations/verl
NGPUS=${NGPUS:-8}
SYNC_EVERY=${SYNC_EVERY:-45}
BG_PIDS=()

log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
st() { "$BOOT_PY" "$ADAPTER/mrgym_verl/store.py" "$@"; }            # put | get | exists | ls | down | up | loop | restore
mark() { echo "$1 $(date -u +%FT%TZ)" | tee -a "$W/out/progress.status"; st put "$W/out/progress.status" "$SR/progress.status" >/dev/null 2>&1 || true; }
upload_logs() { local f; for f in "$W"/out/*.log "$W"/out/*.status "$W"/out/*.json "$W"/out/*.txt; do [ -f "$f" ] && st put "$f" "$SR/logs/$(basename "$f")" >/dev/null 2>&1; done; return 0; }
bg() { BG_PIDS+=("$1"); }
kill_tree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c" "${2:-TERM}"; done; kill -"${2:-TERM}" "$1" 2>/dev/null; return 0; }   # a process and its descendants
stop_bg() { local p; for p in "${BG_PIDS[@]:-}"; do [ -n "$p" ] && kill_tree "$p"; done; serve_stop 2>/dev/null; return 0; }

fail() {  # record, upload every log, leave a marker so that a restarted job does not repeat a failing setup, hold, exit 1
  mark "FAILED $1"; upload_logs
  echo "$(date -u +%FT%TZ) $(hostname) FAILED $1" > "$W/out/FAILED.txt"; st put "$W/out/FAILED.txt" "$SR/FAILED.txt" >/dev/null 2>&1
  log "FAILED $1 - holding for ${HOLD_S} s"; sleep "$HOLD_S"
  stop_bg; exit 1
}
finish() {  # finish "<one line>"  -> DONE marker, exit 0
  mark "done: $1"; upload_logs
  echo "$(date -u +%FT%TZ) $1" > "$W/out/DONE.txt"; st put "$W/out/DONE.txt" "$SR/DONE.txt" >/dev/null 2>&1
  stop_bg; exit 0
}
interrupted() {  # a signal (preemption): no marker, so the requeued job continues from what was uploaded
  kill_trainer TERM; mark "interrupted - what was uploaded stays; the next start continues"; final_sync 2>/dev/null; upload_logs; stop_bg; exit 143
}

crashed() {  # the trainer died for a reason that is not the recipe's (a lost GPU, a collective that timed out): what was
  # uploaded stays and no marker is written, so the same run id can be started again and continues; exit code 75
  kill_trainer TERM; mark "CRASHED $1 - no marker: start the job again to continue"; final_sync 2>/dev/null; upload_logs; stop_bg; exit 75
}

start_run() {
  exec > >(tee -a "$W/out/main.log") 2>&1
  log "start host=$(hostname) run=$RUN_ID stub=$STUB out=$SR work=$W"
  st put "$W/out/main.log" "$SR/logs/main.log" || { log "FATAL: cannot write to $SR (on a node: attach the data-access role of the bucket to the job)"; sleep "$HOLD_S"; exit 1; }
  local m
  for m in DONE.txt FAILED.txt; do
    if st get "$SR/$m" "$W/out/prev_$m" >/dev/null 2>&1; then
      log "$SR/$m exists: $(cat "$W/out/prev_$m"). Nothing to do; use a new RUN_ID for a new run."; exit 0
    fi
  done
  trap interrupted TERM INT
  trap stop_bg EXIT
  if [ "${HEARTBEAT_S:-300}" != 0 ]; then heartbeat & bg $!; fi
  mark "start"
}

heartbeat() {
  while :; do
    { echo "== $(date -u +%FT%TZ) $(hostname) run=$RUN_ID"; tail -n 30 "$W/out/main.log"
      echo "== gpu"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
      echo "== disk"; df -h "$W" | tail -1; echo "== load $(cut -d' ' -f1-3 /proc/loadavg)"
      echo "== metrics"; tail -n 25 "$W/out/metrics.txt" 2>/dev/null; } > "$W/out/heartbeat.txt" 2>&1
    st put "$W/out/heartbeat.txt" "$SR/heartbeat.txt" >/dev/null 2>&1
    sleep "${HEARTBEAT_S:-300}"
  done
}

need_gpus() {
  [ "$STUB" = 1 ] && { log "stub: GPU check skipped"; return 0; }
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$W/out/gpus.txt"
  [ "$(wc -l < "$W/out/gpus.txt")" -ge "$NGPUS" ] || fail "fewer than $NGPUS GPUs"
}

practice_warning() {  # practice_warning <cells>: a training cell that is a practice level is named, loudly; the job goes on
  local out
  out=$("$PYBIN" -m mrgym_verl.instances --practice "$1" 2>&1) || { log "could not look up the kind of the levels of: $1 ($out)"; return 0; }
  [ -z "$out" ] && return 0
  echo "$out" | while read -r line; do log "WARNING: $line"; done
  mark "WARNING practice level among the training cells: $(echo "$out" | head -n 1 | cut -c1-160)"
}

token_budget() {  # sets TOKENS_PER_GPU from the episode length and the memory the GPUs report (mrgym_verl/budget.py; gpus.txt is written by need_gpus)
  local args=(--prompt "${MAX_PROMPT_LEN:-8192}" --response "${MAX_RESPONSE_LEN:-49152}") n
  [ -s "$W/out/gpus.txt" ] && args+=(--gpus "$W/out/gpus.txt")
  [ -n "${GPU_MIB:-}" ] && args+=(--gpu-mib "$GPU_MIB")                  # for a rehearsal without GPUs: the memory of the card that will be used
  [ -n "${TOKENS_PER_GPU:-}" ] && args+=(--asked "$TOKENS_PER_GPU")
  n=$("$PYBIN" -m mrgym_verl.budget "${args[@]}" 2> "$W/out/budget.txt"); local rc=$?
  while read -r line; do log "$line"; done < "$W/out/budget.txt"
  [[ "$n" =~ ^[0-9]+$ ]] || fail "token budget (see budget.txt)"
  if [ "$rc" != 0 ] && [ "${BUDGET_UNMEASURED_OK:-0}" != 1 ]; then
    fail "token budget: one longest episode ($n tokens) is not estimated to fit the GPUs of this node; lower MAX_RESPONSE_LEN, or run train_smoke.sh and set BUDGET_UNMEASURED_OK=1"
  fi
  export TOKENS_PER_GPU=$n
  mark "token budget: TOKENS_PER_GPU=$n"
}

# ---------------------------------------------------------------- model profile (node/models.json)
load_profile() {  # MODEL_PROFILE=<name>: the model's settings as variables; one that the job set itself keeps its value. Without it: nothing
  [ -n "${MODEL_PROFILE:-}" ] || return 0
  local out
  out=$("$BOOT_PY" "$ADAPTER/mrgym_verl/profiles.py" shell "$MODEL_PROFILE" --reasoning "${REASONING:-}" --weights "${MODEL_WEIGHTS:-}" 2>&1) \
    || { echo "[boot] FATAL: MODEL_PROFILE=$MODEL_PROFILE: $out"; exit 2; }
  eval "$out"
  PORTS=(${SERVE_PORTS:-8000 8001}); export QWEN_GPUS=$SERVE_GPUS
  echo "[boot] model profile $MODEL_PROFILE: $MODEL_HF as $MODEL_NAME, weights $PROFILE_WEIGHTS, thinking $REASONING, ${#PORTS[@]} server(s) x tensor parallel $VLLM_TP, sampler temperature $CAL_TEMPERATURE ${CAL_PARAMS:-}"
}
profile_level() {  # profile_level <level>: the variables that depend on the thinking level (REASONING, the server's template arguments, the sampler)
  local out
  out=$("$BOOT_PY" "$ADAPTER/mrgym_verl/profiles.py" level "$MODEL_PROFILE" "$1" --weights "${MODEL_WEIGHTS:-}" 2>&1) || fail "model profile: $out"
  eval "$out"
}
serve_print() {  # the command lines serve.sh would run on a node for the current settings, one per variant and server
  local lora=()
  [ -n "${SERVED_ADAPTER:-}" ] && lora=("QWEN_LORA_MODULES=$SERVED_ADAPTER=WORK/${SERVED_ADAPTER_DIR#"$W/"}" "QWEN_LORA_RANK=$SERVED_ADAPTER_RANK")
  QWEN_W=$W QWEN_TP=${VLLM_TP:-4} QWEN_MAXLEN=${VLLM_MAXLEN:-262144} QWEN_PORTS="${SERVE_PORTS:-8000 8001}" SERVE_VENV="WORK/${SERVE_VENV_NAME:-vvenv}" SERVE_PRINT=1 \
    env ${lora[@]+"${lora[@]}"} bash "$ADAPTER/node/serve.sh" "${REASONING:-medium}" "WORK/models/$(basename "$PROFILE_HF")" "$1"
}

# ---------------------------------------------------------------- python environments
setup_uv() {
  mkdir -p "$W/bin"
  if [ -x "${UV_BIN:-}" ]; then UVBIN=$UV_BIN
  else
    "$BOOT_PY" -m uv --version >/dev/null 2>&1 || "$BOOT_PY" -m pip install -q uv 2>&1 | tail -1
    UVBIN=$("$BOOT_PY" -c "import uv; print(uv.find_uv_bin())" 2>/dev/null); [ -x "$UVBIN" ] || UVBIN=$(command -v uv)
  fi
  [ -x "$UVBIN" ] || fail "uv executable not found"
  ln -sf "$UVBIN" "$W/bin/uv"
  export PATH=$W/bin:$PATH UV_PYTHON_PREFERENCE=only-managed UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$W/uv-python} UV_CACHE_DIR=${UV_CACHE_DIR:-$W/.uv_cache}
  uv --version || fail "uv"
}

env_venv() {   # the environment package (numpy + scipy) in its own venv; PYBIN runs mrgym and mrgym_verl
  if [ "$STUB" = 1 ] && [ "${STUB_SKIP_VENV:-0}" = 1 ]; then
    PYBIN=${STUB_PYTHON:?STUB_PYTHON (an interpreter with numpy and scipy) is required with STUB_SKIP_VENV=1}
    export PYTHONPATH="$REPO/src:$ADAPTER"
  else
    setup_uv
    [ -x "$W/genv/bin/python" ] || { uv venv -q -p 3.12 "$W/genv" && uv pip install -q --python "$W/genv/bin/python" "$REPO" boto3; } || fail "environment package install"
    PYBIN=$W/genv/bin/python
    export PYTHONPATH="$ADAPTER"
  fi
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
  "$PYBIN" -m mrgym.cli --version || fail "environment package does not import"
  "$PYBIN" -c "import mrgym_verl.episode, mrgym_verl.stoprules, mrgym_verl.calsum; print('adapter', mrgym_verl.episode.adapter_sha256()[:12])" || fail "adapter does not import"
  mark "environment ok"
}

vllm_venv() {   # the server environment: $W/vvenv with the pinned vLLM, or the folder and the packages of the model profile
  local vv=$W/${SERVE_VENV_NAME:-vvenv} pkgs=("vllm==${VLLM_VERSION:-0.33.0}") more=() line
  if [ -n "${SERVE_PIP:-}" ]; then pkgs=(); while IFS= read -r line; do [ -n "$line" ] && pkgs+=("$line"); done <<< "$SERVE_PIP"; fi
  while IFS= read -r line; do [ -n "$line" ] && more+=("$line"); done <<< "${SERVE_PIP_ARGS:-}"
  if [ "$STUB" = 1 ]; then
    log "stub: no vLLM environment"
    [ -n "${MODEL_PROFILE:-}" ] && log "on a node: uv venv -q -p 3.12 WORK/${SERVE_VENV_NAME:-vvenv} && uv pip install -q --python WORK/${SERVE_VENV_NAME:-vvenv}/bin/python ${pkgs[*]} huggingface_hub[cli] hf_transfer ${more[*]}"
    return 0
  fi
  # an install that failed leaves the folder: it is used again, so that a second start does not stop at "the folder exists"
  [ -x "$vv/bin/vllm" ] || { { [ -x "$vv/bin/python" ] || uv venv -q -p 3.12 "$vv"; } && uv pip install -q --python "$vv/bin/python" "${pkgs[@]}" "huggingface_hub[cli]" hf_transfer ${more[@]+"${more[@]}"} > "$W/out/server_install.log" 2>&1; } \
    || { tail -n 5 "$W/out/server_install.log"; fail "server environment install (${pkgs[*]}): $(grep -v '^ *$' "$W/out/server_install.log" | tail -n 1 | cut -c1-300)"; }
  "$vv/bin/python" -c "import sysconfig, os, sys; h = os.path.join(sysconfig.get_paths()['include'], 'Python.h'); print('server python', sys.version.split()[0], 'Python.h', os.path.exists(h)); sys.exit(0 if os.path.exists(h) else 1)" || fail "server python has no Python.h"
  "$vv/bin/python" -c "import vllm, transformers, torch; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)" | tee "$W/out/server_version.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || fail "vllm environment"
  HF=$vv/bin/hf; export SERVE_VENV=$vv
  mark "server environment ok"
}

get_model() {   # get_model <hf id> -> MODEL_DIR
  MODEL_DIR=$W/models/$(basename "$1")
  [ "$STUB" = 1 ] && { log "stub: no weights"; return 0; }
  export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=$W/hf_home
  local tries=0 skip=() line
  while IFS= read -r line; do [ -n "$line" ] && skip+=(--exclude "$line"); done <<< "${HF_EXCLUDE:-}"      # a profile may leave files out (other formats of the same weights)
  until "$HF" download "$1" --local-dir "$MODEL_DIR" ${skip[@]+"${skip[@]}"} > "$W/out/hf_download.log" 2>&1; do tries=$((tries+1)); [ $tries -ge 6 ] && break; sleep 30; done
  [ -s "$MODEL_DIR/config.json" ] && [ "$(ls "$MODEL_DIR"/*.safetensors 2>/dev/null | wc -l)" -ge 1 ] || fail "model download ($1)"
  du -sh "$MODEL_DIR"; mark "model done"
}

# ---------------------------------------------------------------- model servers (calibration; verl starts its own)
PORTS=(${SERVE_PORTS:-8000 8001})          # ports of the real servers; the stand-ins of the simulation take free ports
RUN_NONCE=${RUN_NONCE:-$RUN_ID-$$-$(date +%s%N)}

stub_start() {  # stub_start <label> <cells> <seeds> [<name>=<model>]: a stand-in server on a free port; prints the port; pid in $W/out/server_<label>.pid
  # With <name>=<model> it answers the model name <name> only, as its model <model> would be: the name of an adapter (mixstub --serve-as).
  # With $ADDENDUM_FILE (the task addendum of the job) it knows the instances by the first user message of that job (mixstub --task-addendum)
  local pf=$W/out/server_$1.port t0
  rm -f "$pf"
  "$PYBIN" -m mrgym_verl.mixstub --port 0 --port-file "$pf" --nonce "$RUN_NONCE" --cells "$2" --seeds "$3" ${4:+--serve-as "$4"} ${ADDENDUM_FILE:+--task-addendum "$ADDENDUM_FILE"} > "$W/out/stub_$1.log" 2>&1 &
  echo $! > "$W/out/server_$1.pid"
  t0=$(date +%s)
  until [ -s "$pf" ]; do
    kill -0 "$(cat "$W/out/server_$1.pid")" 2>/dev/null || { tail -n 5 "$W/out/stub_$1.log" >&2; return 1; }
    [ $(( $(date +%s) - t0 )) -gt 120 ] && return 1
    sleep 0.2
  done
  cat "$pf"
}

check_servers() {  # check_servers <model name>: every port answers, with this run's server (not one left by, or started for, another run), and
  # serves <model name>: the served name of the model or, with an adapter, the name of the adapter
  local port body
  for port in "${PORTS[@]}"; do
    if [ "$STUB" = 1 ]; then
      body=$(curl -s -m 5 "http://127.0.0.1:$port/health") || { log "no answer on port $port"; return 1; }
      echo "$body" | grep -q "\"nonce\": \"$RUN_NONCE\"" || { log "port $port is answered by another run's server: $body"; return 1; }
      [ -n "${SERVED_ADAPTER:-}" ] || continue        # the stand-in lists its names as a server does only where it serves an adapter's
    fi
    body=$(curl -s -m 30 "http://127.0.0.1:$port/v1/models") || { log "no answer on port $port"; return 1; }
    echo "$body" | grep -q "\"id\": *\"$1\"" || { log "port $port does not serve $1: $(echo "$body" | head -c 300)"; return 1; }
  done
}

serve_start() {  # serve_start <served name> <stub cells> <stub seeds>. After get_adapter the servers start with LoRA on and the adapter
  # registered under its name (serve.sh then leaves out every variant with speculative decoding), and the name every port must serve is the adapter's
  local port i lora=()
  [ -n "${SERVED_ADAPTER:-}" ] && lora=("QWEN_LORA_MODULES=$SERVED_ADAPTER=$SERVED_ADAPTER_DIR" "QWEN_LORA_RANK=$SERVED_ADAPTER_RANK")
  if [ "$STUB" = 1 ]; then
    PORTS=()
    for ((i = 0; i < ${STUB_SERVERS:-1}; i++)); do port=$(stub_start "$i" "$2" "$3" ${SERVED_ADAPTER:+"$SERVED_ADAPTER=$1"}) || return 1; PORTS+=("$port"); done
    if [ -n "${MODEL_PROFILE:-}" ]; then   # what a node would run instead, for the reader of a rehearsal
      serve_print "$PROFILE_SERVED_NAME" > "$W/out/serve_cmdline.txt"; while read -r line; do log "on a node: $line"; done < "$W/out/serve_cmdline.txt"
    fi
  else
    QWEN_W=$W QWEN_TP=${VLLM_TP:-4} QWEN_MAXLEN=${VLLM_MAXLEN:-262144} QWEN_PORTS="${PORTS[*]}" env ${lora[@]+"${lora[@]}"} \
      bash "$ADAPTER/node/serve.sh" "${REASONING:-medium}" "$MODEL_DIR" "$1" \
      || { for port in "${PORTS[@]}"; do st put "$W/out/vllm_$port.log" "$SR/logs/vllm_$port.log" >/dev/null 2>&1; done; return 1; }
  fi
  check_servers "${SERVED_ADAPTER:-$1}" || return 1
  mark "servers ready (ports ${PORTS[*]})${SERVED_ADAPTER:+, adapter $SERVED_ADAPTER}"
}
serve_stop() {
  local f
  for f in "$W"/out/server_*.pid "$W"/run/vllm_*.pid; do [ -f "$f" ] && { kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; }; done
  return 0
}

# ---------------------------------------------------------------- the watch of the servers during the plan (calibrate.sh)
WATCH_EVERY=${WATCH_EVERY:-120}; WATCH_TIMEOUT=${WATCH_TIMEOUT:-60}
DROPPED=()                                 # "<port> (<utc>)" of every server this start dropped

port_of() { echo "${PORTS[$(( $1 % ${#PORTS[@]} ))]}"; }   # port_of <process>: the server a process of the plan plays on, among those in use

plan_goes_on() {  # plan_goes_on <pass>: may pass <pass> of the plan be played? Three passes, one more for every server dropped, and never without a server
  [ "$1" -le $(( 3 + ${#DROPPED[@]} )) ] && [ "${#PORTS[@]}" -gt 0 ]
}

server_generates() {  # server_generates <port> <model name>: the server completes one token of a chat request within WATCH_TIMEOUT seconds; if
  # not, prints why. A server whose engine stands still answers /health and /v1/models and accepts this request too: it never answers it
  local body
  body=$(curl -sS -m "$WATCH_TIMEOUT" "http://127.0.0.1:$1/v1/chat/completions" -H 'content-type: application/json' \
      -d "{\"model\":\"$2\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word ready.\"}],\"max_tokens\":1}" 2>&1) \
    && [[ "$body" == *'"choices"'* ]] || { echo "$body" | head -c 300; return 1; }
}

watch_servers() {  # watch_servers <model name> <pass>: the watch of one pass, started in the background after its processes (PIDS, in the order of
  # the plan). Every WATCH_EVERY seconds each server in use must generate; one that does not, twice in a row, is dropped
  local port why fails=()
  while sleep "$WATCH_EVERY"; do
    for port in "${PORTS[@]}"; do
      [ "${fails[$port]:-0}" -lt 2 ] || continue                       # dropped earlier in this pass
      if why=$(server_generates "$port" "$1"); then fails[$port]=0; continue; fi
      fails[$port]=$(( ${fails[$port]:-0} + 1 ))
      log "server watch: port $port completed no token within $WATCH_TIMEOUT s, ${fails[$port]} time(s) in a row: $why"
      [ "${fails[$port]}" -lt 2 ] || drop_server "$port" "$2"
    done
  done
}

drop_server() {  # drop_server <port> <pass>: a server that does not generate leaves the job. Marked, noted in run_config.json of the records ($CAL)
  # and written to $W/out/dropped.txt (settle_drops reads it after the pass); the server is killed with its children, so that its GPUs are free;
  # last, the processes of the pass that play on it are ended. Each is stopped first: it starts no further cell while its children are ended
  local p f g ended=() utc; utc=$(date -u +%FT%TZ)
  mark "DROPPED the server on port $1 in pass $2 of the plan: it completed no token in two checks $WATCH_EVERY s apart"
  "$PYBIN" -m mrgym_verl.dropped --records "$CAL" --port "$1" --utc "$utc" --pass "$2" || log "port $1: the drop was not noted in run_config.json"
  echo "$1 $utc" >> "$W/out/dropped.txt"
  f=$W/run/vllm_$1.pid
  for g in "$W"/out/server_*.pid; do [ "$(cat "${g%.pid}.port" 2>/dev/null)" = "$1" ] && f=$g; done     # the stand-in that took this port
  [ -f "$f" ] && { kill_tree "$(cat "$f")" KILL; rm -f "$f"; }
  for p in "${!PIDS[@]}"; do
    [ "$(port_of "$p")" = "$1" ] && kill -STOP "${PIDS[$p]}" 2>/dev/null || continue                    # another server's, or its share is finished
    kill_tree "${PIDS[$p]}"; kill -CONT "${PIDS[$p]}" 2>/dev/null; ended+=("$p")
  done
  log "port $1: server killed, process(es) ${ended[*]:-none} of the plan ended; their episodes without a completed record are played in the next pass"
}

settle_drops() {  # after a pass, its watch ended: the servers dropped so far ($W/out/dropped.txt) are out of PORTS and listed in DROPPED
  local port utc
  DROPPED=()
  while read -r port utc; do
    DROPPED+=("$port ($utc)")
    PORTS=($(printf '%s\n' ${PORTS[@]+"${PORTS[@]}"} | grep -vx "$port"))
  done < "$W/out/dropped.txt"
}

# ---------------------------------------------------------------- a trained adapter beside the base model (mrgym_verl/lora.py)
lora_tool() { "$BOOT_PY" "$ADAPTER/mrgym_verl/lora.py" "$@"; }

get_adapter() {  # get_adapter <uri> <name>: the adapter of <uri> (a trainer checkpoint global_step_N, or a PEFT adapter folder) on the work
  # disk as a PEFT folder. Sets SERVED_ADAPTER (the name), SERVED_ADAPTER_DIR, SERVED_ADAPTER_RANK (the server's --max-lora-rank) and
  # SERVED_ADAPTER_ID ("step N, sha256 ..."); $W/adapter/identity.json holds what it is (URI, step, hash). A checkpoint is converted with the
  # torch of the server environment, so call it after vllm_venv
  local d=$W/adapter py=$PYBIN
  mkdir -p "$d"
  lora_tool fetch --uri "$1" --out "$d" > "$W/out/adapter_fetch.log" 2>&1 || fail "adapter: $(tail -n 1 "$W/out/adapter_fetch.log" | sed 's/^adapter: //' | cut -c1-400)"
  log "$(tail -n 1 "$W/out/adapter_fetch.log")"
  if grep -q '"kind": "checkpoint"' "$d/source.json"; then
    [ "$STUB" = 1 ] || py=$SERVE_VENV/bin/python          # torch and safetensors come with the server
    PYTHONPATH="$ADAPTER" "$py" -m mrgym_verl.lora convert --dir "$d" --base "$MODEL_HF" > "$W/out/adapter_convert.log" 2>&1 \
      || fail "adapter conversion: $(tail -n 1 "$W/out/adapter_convert.log" | sed 's/^adapter: //' | cut -c1-400)"
    log "$(tail -n 1 "$W/out/adapter_convert.log")"; cp "$d/conversion.json" "$W/out/adapter_conversion.json"
  fi
  lora_tool identity --dir "$d" --name "$2" --base "$MODEL_HF" --base-name "${MODEL_NAME:-}" > "$W/out/adapter.txt" 2>&1 \
    || fail "adapter: $(tail -n 1 "$W/out/adapter.txt" | sed 's/^adapter: //' | cut -c1-400)"
  cp "$d/identity.json" "$W/out/adapter_identity.json"
  SERVED_ADAPTER=$2
  IFS=$'\t' read -r SERVED_ADAPTER_DIR SERVED_ADAPTER_RANK SERVED_ADAPTER_ID < <("$BOOT_PY" -c 'import json, sys
i = json.load(open(sys.argv[1])); a = i["adapter"]
print(i["folder"], i["max_lora_rank"], ("" if a["step"] is None else "step %s, " % a["step"]) + "sha256 " + a["sha256"][:12], sep="\t")' "$d/identity.json")
  [ -f "$SERVED_ADAPTER_DIR/adapter_model.safetensors" ] && [[ "$SERVED_ADAPTER_RANK" =~ ^[0-9]+$ ]] || fail "adapter: identity.json names no folder to serve"
  mark "adapter ok: $(tail -n 1 "$W/out/adapter.txt" | cut -c1-400)"
}

adapter_fits() {  # adapter_fits <model folder>: in and out of every layer of the adapter against the base weights, read from the headers of the
  # weight files (no GPU): an adapter of another model stops the job before a server is started
  [ "$STUB" = 1 ] && { log "stub: the adapter is not compared with base weights (there are none)"; return 0; }
  lora_tool fits --dir "$W/adapter" --model-dir "$1" > "$W/out/adapter_fits.txt" 2>&1 || fail "adapter: $(tail -n 1 "$W/out/adapter_fits.txt" | sed 's/^adapter: //' | cut -c1-400)"
  log "$(tail -n 1 "$W/out/adapter_fits.txt")"
}

records_setting() {  # records_setting --records <cal folder or URI> ... [--name <adapter name> | --identity <identity.json> --write]: one records
  # folder holds one model. Refuses the start when the base model would play into the records of an adapter, an adapter into the records of
  # the base model, into those of another adapter, or into its own on another base model; --write notes the adapter in run_config.json of
  # the folder (mrgym_verl/lora.py setting)
  local out=$W/out/records_setting.txt
  lora_tool setting "$@" > "$out" 2>&1 || refuse_start "records: $(tail -n 1 "$out" | sed 's/^adapter: //' | cut -c1-600)"
  [ -s "$out" ] && log "$(tail -n 1 "$out")"
  return 0
}

addendum_setting() {  # addendum_setting --records <cal folder or URI> ...: one records folder holds one task addendum, or none. Refuses the start
  # when $ADDENDUM_FILE (the addendum of the job; empty: none) cannot be used, or is not what the model episodes of a folder were played with
  # (mrgym_verl/addendum.py; the harness has the same rule and names the addendum in run_config.json)
  local said
  said=$("$PYBIN" -m mrgym_verl.addendum "$@" ${ADDENDUM_FILE:+--file "$ADDENDUM_FILE"} 2>&1) || refuse_start "$(echo "$said" | tail -n 1 | cut -c1-600)"
  [ -n "$said" ] && mark "$said"
  return 0
}

refuse_start() {  # refuse_start <one line>: the variables of this start do not fit what the records hold. Say so, upload the logs, exit 2.
  # Nothing was played and no marker is written: the run that owns the records stays as it is and continues when it is started with its own
  # variables (a FAILED marker would end it)
  mark "REFUSED $1"; upload_logs
  log "REFUSED $1 - nothing was played, no marker was written"
  stop_bg; exit 2
}

served_requests() {  # the simulation with an adapter: the requests each stand-in got, by the model name they carried. Fails when a request
  # carried another name than the adapter's (on a node such a request would be answered by the base model)
  local port
  for port in "${PORTS[@]}"; do
    curl -s -m 5 "http://127.0.0.1:$port/health" | "$BOOT_PY" -c 'import json, sys
got = json.load(sys.stdin).get("requests") or {}
print("requests by model name:", json.dumps(got, sort_keys=True))
sys.exit(0 if set(got) <= {sys.argv[1]} else 1)' "$SERVED_ADAPTER" || return 1
  done
}

# ---------------------------------------------------------------- mirror of a folder (records, checkpoints)
mirror_start() {  # mirror_start <local dir> <sub-prefix>: pull what a previous start uploaded, then upload continuously
  MIRROR_DIR=$1; MIRROR_URI=$SR/$2; mkdir -p "$MIRROR_DIR"
  st down "$MIRROR_URI" "$MIRROR_DIR" || fail "mirror download ($MIRROR_URI)"
  "$BOOT_PY" "$ADAPTER/mrgym_verl/store.py" loop "$MIRROR_DIR" "$MIRROR_URI" "$SYNC_EVERY" > "$W/out/sync.log" 2>&1 & MIRROR_PID=$!; bg $MIRROR_PID   # the interpreter itself, so that killing the pid ends it
}
final_sync() { [ -n "${MIRROR_DIR:-}" ] && st up "$MIRROR_DIR" "$MIRROR_URI" >> "$W/out/sync.log" 2>&1; return 0; }

sim_die() {  # sim_die <stage>: in the simulation, SIM_DIE_AT=<stage> kills this job the hard way at that point (a preemption)
  if [ "$STUB" = 1 ] && [ "${SIM_DIE_AT:-}" = "$1" ]; then
    log "SIM_DIE_AT=$1: killing the job (simulated preemption; no marker, no final upload)"
    trap - EXIT TERM INT
    trap '' PIPE; exec > /dev/null 2>&1                 # the log pipe dies with the children; nothing more is written
    serve_stop; kill_trainer KILL
    local p; for p in $(pgrep -P $$ 2>/dev/null); do kill_tree "$p" KILL; done
    kill -9 $$
  fi
}

# ---------------------------------------------------------------- the trainer's environment (train_smoke.sh, train.sh)
verl_env() {
  R=$W/rl; mkdir -p "$R"
  if [ "$STUB" = 1 ]; then log "stub: verl is not installed; launch.sh runs mrgym_verl.sim"; TRAIN_PY=$PYBIN; return 0; fi
  local ref=${VERL_REF:-8357f1e0a7ce4c06dc970c2c637d49b33815f5cc}
  [ -d "$R/verl/.git" ] || git clone -q https://github.com/verl-project/verl.git "$R/verl" || fail "verl clone"
  git -C "$R/verl" fetch -q --depth 1 origin "$ref" && git -C "$R/verl" checkout -q "$ref" || fail "verl checkout $ref"
  ( cd "$R/verl" && uv sync --frozen --extra vllm --extra fsdp > "$W/out/uv_sync.log" 2>&1 ) || fail "uv sync of verl (see uv_sync.log)"
  uv pip install -q --python "$R/verl/.venv/bin/python" "$REPO" boto3 > "$W/out/pip_env.log" 2>&1 || fail "environment package install into the trainer's environment"
  TRAIN_PY=$R/verl/.venv/bin/python
  "$TRAIN_PY" - <<PY || fail "imports / CUDA in the trainer's environment"
import torch, vllm, verl, mrgym, boto3
assert torch.cuda.is_available() and torch.cuda.device_count() >= $NGPUS, (torch.cuda.is_available(), torch.cuda.device_count())
print("torch", torch.__version__, "vllm", vllm.__version__, "mrgym", mrgym.__version__, mrgym.ENGINE_ID)
PY
  HF=$R/verl/.venv/bin/hf; [ -x "$HF" ] || { uv venv -q -p 3.12 "$W/hfenv" && uv pip install -q --python "$W/hfenv/bin/python" "huggingface_hub[cli]" hf_transfer && HF=$W/hfenv/bin/hf; } || fail "download tool"
  mark "trainer environment ok"
}

cpu_gate() {  # the adapter with verl's own code and the model's tokenizer, no GPU: wrong override keys, template and parser mismatches stop here
  [ "$STUB" = 1 ] && { log "stub: CPU gate skipped (it needs verl; see SIMULATION.md for its own run)"; return 0; }
  ( cd "$R/verl" && export PYTHONPATH="$ADAPTER" && source "$ADAPTER/overrides.sh" && printf '%s\n' "${OVERRIDES[@]}" > "$R/overrides_gate.txt" \
    && cp "$ADAPTER/config/agent_loops.yaml" "$LOOP_CONFIG" \
    && "$TRAIN_PY" -m mrgym_verl.dryrun --tokenizer "$MODEL_DIR" --overrides "$R/overrides_gate.txt" --cells "$1" --seeds 100-101 ${DRYRUN_ALLOW_TEMPLATE_DIFF:+--allow-template-diff "$DRYRUN_ALLOW_TEMPLATE_DIFF"} \
         --model-type "$("$TRAIN_PY" -c "import json;print(json.load(open('$MODEL_DIR/config.json'))['model_type'])")" --out "$R/dryrun" ) > "$W/out/dryrun.log" 2>&1 \
    || fail "CPU gate of the adapter (see dryrun.log)"
  grep -q "DRYRUN PASS" "$W/out/dryrun.log" || fail "CPU gate did not pass"
  mark "CPU gate ok"
}

gpu_mem_watch() {  # peak memory per GPU, sampled every 5 s -> $W/out/gpu_mem_peak.txt
  [ "$STUB" = 1 ] && return 0
  ( peak=""; while :; do
      cur=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' ')
      peak=$("$BOOT_PY" -c "import sys; a=[int(x) for x in sys.argv[1].split()]; b=[int(x) for x in sys.argv[2].split()] or [0]*len(a); print(' '.join(str(max(x,y)) for x,y in zip(a,b)))" "$cur" "$peak" 2>/dev/null)
      echo "peak MiB per GPU: $peak" > "$W/out/gpu_mem_peak.txt"; sleep 5
    done ) & bg $!
}

kill_trainer() { [ -f "$W/out/trainer.pgid" ] && kill -"${1:-TERM}" -- -"$(cat "$W/out/trainer.pgid")" 2>/dev/null; return 0; }

launch_trainer() {  # launch_trainer <log file> [VAR=value ...]: integrations/verl/launch.sh as the first process of its own process group; sets RC
  local logf=$1; shift
  rm -f "$W/out/trainer.pgid"
  ( [ "$STUB" = 1 ] || { cd "$R/verl" && source .venv/bin/activate; }
    export "$@" PYTHON="$TRAIN_PY" MRGYM_STUB="$STUB"
    exec setsid -w bash -c 'echo $$ > "$0"; exec bash "$1"' "$W/out/trainer.pgid" "$ADAPTER/launch.sh" ) >> "$logf" 2>&1 &
  wait $!; RC=$?
  [ "$STUB" = 1 ] || "$R/verl/.venv/bin/ray" stop --force >/dev/null 2>&1
  if [ "$STUB" = 1 ] && [ "$RC" = 137 ] && [ -n "${SIM_DIE_AT_STEP:-}${SIM_DIE_IN_PART:-}" ]; then SIM_DIE_AT=trainer sim_die trainer; fi   # the stand-in was "preempted"
  return 0
}
