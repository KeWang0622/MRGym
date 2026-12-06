#!/bin/bash
# Start (or restart) vLLM servers for one open-weight model on one 8-GPU node: by default two servers, GPUs 0-3 -> :8000
# and GPUs 4-7 -> :8001, tensor parallel 4. Used by calibrate.sh and serve_smoke.sh (the training scripts let verl start
# its own replicas).
# Usage: serve.sh <reasoning_effort: medium|xhigh|low|off> <model_dir> <served_name>      (off: the template's enable_thinking=false)
# Variables: QWEN_W (work folder), QWEN_TP (4), QWEN_MAXLEN (262144), QWEN_PORTS ("8000 8001"), QWEN_GPUS ("0,1,2,3 4,5,6,7"),
#            QWEN_MAX_SEQS (32), QWEN_LORA_MODULES / QWEN_LORA_ENABLE / QWEN_LORA_RANK (serve adapters next to the base model).
#            One server per port, each on its own GPU group: more ports than GPU groups is refused (exit 2) before anything
#            is stopped or started.
# Writes $W/out/serve.status ("ready <mode>" or "failed") and keeps server logs in $W/out/vllm_<port>.log.
# Fallback chain if a server does not become healthy: drop MTP speculative decoding, then drop --language-model-only.
#
# Adapters. QWEN_LORA_MODULES="name=folder [name=folder ...]" (PEFT folders) starts every server with LoRA on, the adapters
# registered under their names beside the served name of the base model, and --max-lora-rank QWEN_LORA_RANK (32; it must
# hold the largest rank). QWEN_LORA_ENABLE=1 alone turns LoRA on for adapters loaded at run time. With LoRA on no
# variant with speculative decoding is started: a variant whose options hold --speculative-config is left out of the
# chain, whoever named the chain (the default one becomes "nomtp plain"); a chain that holds no other variant is refused.
#
# What depends on the model is a variable whose default is the value of the model every stored run served, so that the
# command line without any of them is the one of those runs. A model profile (node/models.json through lib.sh) sets them:
#   SERVE_VENV               folder of the server environment                                      $W/vvenv
#   SERVE_TOOL_PARSER        --tool-call-parser                                                    qwen3_coder
#   SERVE_REASONING_PARSER   --reasoning-parser; empty: the option is left out                     qwen3
#   SERVE_TEMPLATE_KW        --default-chat-template-kwargs, a JSON object; empty: left out        from <reasoning_effort>
#   SERVE_COMMON_ARGS        options of every variant, one per line                                --mm-encoder-tp-mode data
#   SERVE_VARIANTS           the fallback chain, names in order                                    "full nomtp plain"
#   SERVE_VARIANT_ARGS       options of a variant, one "<variant><TAB><option>" per line           (the chain above)
#   SERVE_PRINT=1            print the command line of every variant and server; start and stop nothing
set -u
W=${QWEN_W:?QWEN_W (work folder) is required}
EFFORT=${1:-medium}
MODEL_DIR=${2:?model folder}
NAME=${3:?served name}
VENV=${SERVE_VENV:-$W/vvenv}
TP=${QWEN_TP:-4}
MAXLEN=${QWEN_MAXLEN:-262144}
read -r -a PORTS <<< "${QWEN_PORTS:-8000 8001}"; read -r -a GPUS <<< "${QWEN_GPUS:-0,1,2,3 4,5,6,7}"
LORA_ON=${QWEN_LORA_MODULES:-}${QWEN_LORA_ENABLE:-}   # QWEN_LORA_ENABLE=1: LoRA on, adapters loaded at runtime (/v1/load_lora_adapter)
PRINT=${SERVE_PRINT:-0}
mkdir -p $W/out $W/run
refuse() {  # refuse <text>: one line on stderr and, unless only printing, as the status; exit 2. Nothing was stopped or started
  echo "serve.sh: $1" >&2
  [ "$PRINT" = 1 ] || echo "failed $(date -u +%FT%TZ) $1" > $W/out/serve.status
  exit 2
}
[ "${#PORTS[@]}" -le "${#GPUS[@]}" ] || refuse "${#PORTS[@]} port(s) (${PORTS[*]}) for ${#GPUS[@]} GPU group(s) (${GPUS[*]}): every server needs a GPU group of its own; give QWEN_GPUS one group per port, or fewer ports"
if [ "$EFFORT" = off ]; then TEMPLATE_KW='{"enable_thinking":false}'; else TEMPLATE_KW="{\"reasoning_effort\":\"$EFFORT\"}"; fi
TEMPLATE_KW=${SERVE_TEMPLATE_KW-$TEMPLATE_KW}
TOOL_PARSER=${SERVE_TOOL_PARSER:-qwen3_coder}
REASONING_PARSER=${SERVE_REASONING_PARSER-qwen3}
COMMON_ARGS=${SERVE_COMMON_ARGS-$'--mm-encoder-tp-mode\ndata'}
VARIANT_ARGS=${SERVE_VARIANT_ARGS-$'full\t--language-model-only\nfull\t--speculative-config\nfull\t{"method":"mtp","num_speculative_tokens":3}\nnomtp\t--language-model-only'}
COMMON=(); while IFS= read -r line; do [ -n "$line" ] && COMMON+=("$line"); done <<< "$COMMON_ARGS"
[ "$PRINT" = 1 ] || echo "starting $(date -u +%FT%TZ) effort=$EFFORT template kwargs=$TEMPLATE_KW" > $W/out/serve.status

stop_servers() {
  for f in $W/run/vllm_*.pid; do [ -f "$f" ] && { kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; }; done
  # also any stray vllm engine processes
  for p in $(pgrep -f "[v]llm serve"); do kill "$p" 2>/dev/null; done
  sleep 5
  for p in $(pgrep -f "[v]llm serve"); do kill -9 "$p" 2>/dev/null; done
  sleep 3
}

launch() {  # launch <variant>: one server per port; the options of the variant come after the common ones
  local variant=$1 i port gpus extra args v a
  for i in "${!PORTS[@]}"; do
    port=${PORTS[$i]}; gpus=${GPUS[$i]}
    extra=()
    while IFS=$'\t' read -r v a; do [ "$v" = "$variant" ] && [ -n "$a" ] && extra+=("$a"); done <<< "$VARIANT_ARGS"
    if [ -n "${QWEN_LORA_MODULES:-}${QWEN_LORA_ENABLE:-}" ]; then
      extra+=(--enable-lora --max-lora-rank "${QWEN_LORA_RANK:-32}" --max-loras 2 --max-cpu-loras 4)
      # shellcheck disable=SC2206
      [ -n "${QWEN_LORA_MODULES:-}" ] && extra+=(--lora-modules ${QWEN_LORA_MODULES})
    fi
    args=(serve "$MODEL_DIR"
      --served-model-name "$NAME" --host 127.0.0.1 --port "$port"
      --tensor-parallel-size "$TP" --max-model-len "$MAXLEN" --max-num-seqs "${QWEN_MAX_SEQS:-32}"
      --gpu-memory-utilization 0.90 --enable-prefix-caching
      --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
    [ -n "$REASONING_PARSER" ] && args+=(--reasoning-parser "$REASONING_PARSER")
    args+=(${COMMON[@]+"${COMMON[@]}"})
    [ -n "$TEMPLATE_KW" ] && args+=(--default-chat-template-kwargs "$TEMPLATE_KW")
    args+=(${extra[@]+"${extra[@]}"})
    if [ "$PRINT" = 1 ]; then
      printf 'variant=%s CUDA_VISIBLE_DEVICES=%s VLLM_USE_RUST_FRONTEND=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=%s %q' "$variant" "$gpus" "${LORA_ON:+True}" "$VENV/bin/vllm"
      printf ' %q' "${args[@]}"; echo
      continue
    fi
    # Python frontend: the Rust frontend returned 501 on one route in an earlier job; the Python one served every run since.
    CUDA_VISIBLE_DEVICES=$gpus VLLM_USE_RUST_FRONTEND=0 VLLM_ALLOW_RUNTIME_LORA_UPDATING=${LORA_ON:+True} nohup "$VENV/bin/vllm" "${args[@]}" \
      > "$W/out/vllm_${port}_${variant}.log" 2>&1 &
    echo $! > "$W/run/vllm_${port}.pid"
    ln -sf "$W/out/vllm_${port}_${variant}.log" "$W/out/vllm_${port}.log"
  done
}

healthy() {  # healthy <timeout_s>
  local t0=$(date +%s) ok
  while :; do
    ok=1
    for port in "${PORTS[@]}"; do curl -s -m 3 -o /dev/null "http://127.0.0.1:$port/health" || ok=0; done
    [ $ok = 1 ] && return 0
    for port in "${PORTS[@]}"; do
      if ! kill -0 "$(cat "$W/run/vllm_${port}.pid" 2>/dev/null)" 2>/dev/null; then return 1; fi   # a server died
    done
    [ $(( $(date +%s) - t0 )) -gt "$1" ] && return 1
    sleep 10
  done
}

VARIANTS=${SERVE_VARIANTS:-full nomtp plain}
if [ -n "${LORA_ON}" ]; then   # no speculative decoding beside adapters: the variants that ask for it are left out, also of a profile's chain
  KEPT=""
  for variant in $VARIANTS; do
    spec=0; while IFS=$'\t' read -r v a; do [ "$v" = "$variant" ] && [ "$a" = --speculative-config ] && spec=1; done <<< "$VARIANT_ARGS"
    [ "$spec" = 1 ] || KEPT="$KEPT $variant"
  done
  [ -n "$KEPT" ] || refuse "with LoRA on no variant with speculative decoding is started, and the chain \"$VARIANTS\" holds no other: name one without --speculative-config (SERVE_VARIANTS, SERVE_VARIANT_ARGS)"
  VARIANTS=${KEPT# }
fi
if [ "$PRINT" = 1 ]; then for variant in $VARIANTS; do launch "$variant"; done; exit 0; fi
stop_servers
for variant in $VARIANTS; do
  echo "launch variant=$variant $(date -u +%FT%TZ)" >> $W/out/serve.status
  T0=$(date +%s)
  launch "$variant"
  if healthy 2400; then
    echo "ready $variant effort=$EFFORT $(date -u +%FT%TZ)" >> $W/out/serve.status
    echo "loaded in $(( $(date +%s) - T0 )) s" >> $W/out/serve.status
    # one completion to confirm the chat template + reasoning parser work
    curl -s -m 600 "http://127.0.0.1:${PORTS[0]}/v1/chat/completions" -H 'content-type: application/json' \
      -d "{\"model\":\"$NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word ready.\"}],\"max_tokens\":512}" \
      > $W/out/serve_probe.json 2>&1
    head -c 1500 $W/out/serve_probe.json >> $W/out/serve.status; echo >> $W/out/serve.status
    exit 0
  fi
  echo "variant=$variant failed $(date -u +%FT%TZ)" >> $W/out/serve.status
  for port in "${PORTS[@]}"; do tail -40 "$W/out/vllm_${port}_${variant}.log" >> $W/out/serve.status; done
  stop_servers
done
echo "failed $(date -u +%FT%TZ)" >> $W/out/serve.status
exit 1
