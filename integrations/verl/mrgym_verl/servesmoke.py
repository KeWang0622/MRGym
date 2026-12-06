"""The report of the serve smoke (``node/serve_smoke.sh``): can this model be served and played through its tools?

    python servesmoke.py level  --records DIR --level off --out level_off.json [--written-min 0.5] [--set key=value ...]
    python servesmoke.py error  --work WORK                      # the server's own error text, from its logs
    python servesmoke.py report --work WORK --verdict "PASS" [--set key=value ...]

``level`` reads the episode records of one thinking level and writes what the smoke asks of them. Its exit code is 1,
with one line that names the cause, when

    an episode ended with an endpoint error                 (the line carries the server's message)
    no call of the model reached a tool                     (the tool-call parser does not read the model's format)
    no tool result was followed by a further reply          (the chat template refuses the conversation it wrote)
    the share of calls taken as written is below the floor  (0.5: most calls are refused for their shape or vocabulary)
    the server refused a field of the request               (a sampler value or the reasoning effort of the profile)

``report`` joins the levels with what the job measured (server version, load time, peak memory per GPU) into
``serve_smoke_report.json`` and prints the text form. Its last line is ``SERVE SMOKE PASS`` or
``SERVE SMOKE FAIL <stage>: <reason>``.

Standard library only, so that the report of a failed install can still be written with the image's interpreter.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

SCHEMA = "mrgym-serve-smoke/1"
ERROR_LINE = re.compile(r"(^|[\s.])\w*(Error|Exception)\b[^\n]*:|out of memory|No available memory|error: |ERROR |Traceback \(most recent call last\)", re.I)


def _records(folder: str) -> list[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "episodes", "*", "*", "*", "*", "*", "record.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            pass
    return out


def level_facts(records: list[dict]) -> dict:
    """What the smoke reads from the episode records of one thinking level."""
    done = [r for r in records if r.get("status") == "completed"]
    errors = [r for r in records if r.get("status") != "completed"]
    face = [r.get("interface") or {} for r in done]
    calls = sum(i.get("calls", 0) for i in face)
    tax = sum(i.get("shape", 0) + i.get("vocabulary", 0) for i in face)
    tokens, seconds = sum(r.get("tokens_out") or 0 for r in done), sum(r.get("model_s") or 0.0 for r in done)
    dropped = sorted({p for r in records for p in r.get("params_dropped") or []})
    outcomes: dict = {}
    for r in done:
        outcomes[r.get("outcome") or r.get("stop_reason")] = outcomes.get(r.get("outcome") or r.get("stop_reason"), 0) + 1
    return dict(episodes=len(records), completed=len(done), endpoint_errors=len(errors),
                first_endpoint_error=(errors[0].get("infra_error") if errors else None),
                passed=sum(bool(r.get("passed")) for r in done), outcomes=dict(sorted(outcomes.items())),
                cells=sorted({f"{r.get('env_id')}:{r.get('level')}" for r in records}),
                replies=sum(r.get("turns") or 0 for r in done), tool_calls=calls, calls_executed=sum(i.get("executed", 0) for i in face),
                calls_taken_as_written=None if not calls else round(1.0 - tax / calls, 4),
                round_trip_episodes=sum(1 for r, i in zip(done, face) if i.get("executed", 0) > 0 and (r.get("turns") or 0) >= 2),
                cut_reply_episodes=sum(1 for i in face if i.get("cut_replies")),
                completion_tokens=tokens, reasoning_tokens=sum(r.get("tokens_reasoning") or 0 for r in done),
                tokens_estimated=any(r.get("tokens_estimated") for r in done), model_seconds=round(seconds, 1),
                tokens_per_second_per_stream=None if not seconds else round(tokens / seconds, 1),
                sent=next((dict((r.get("sampler") or {}).get("sent") or r.get("params_sent") or {}) for r in done), {}), refused_fields=dropped)


def level_problem(f: dict, written_min: float = 0.5) -> str | None:
    """The first reason this level fails the smoke, or None."""
    if not f["episodes"]:
        return "no episode was played"
    if f["endpoint_errors"]:
        return f"{f['endpoint_errors']} of {f['episodes']} episode(s) ended with an endpoint error: {str(f['first_endpoint_error'])[:400]}"
    if f["refused_fields"]:
        return f"the server refused request field(s) {f['refused_fields']} of the profile"
    if not f["calls_executed"]:
        return (f"tool-call parser mismatch: no call of the model reached a tool in {f['episodes']} episode(s) "
                f"({f['replies']} replies, {f['tool_calls']} call(s) seen by the harness)")
    if not f["round_trip_episodes"]:
        return "no tool result was followed by a further reply of the model"
    if f["calls_taken_as_written"] is not None and f["calls_taken_as_written"] < written_min:
        return f"calls taken as written: {100 * f['calls_taken_as_written']:.1f} % of {f['tool_calls']} (floor {100 * written_min:.0f} %)"
    return None


def server_error(work: str) -> str:
    """The server's own words about a failed start: the last line of its newest logs that reads like an error, else
    their last line. Empty when there is no log."""
    out = os.path.join(work, "out")
    paths = sorted(glob.glob(os.path.join(out, "vllm_*.log")), key=os.path.getmtime, reverse=True) + [os.path.join(out, "serve.status")]
    fallback = ""
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        except OSError:
            continue
        hits = [ln for ln in lines if ERROR_LINE.search(ln) and not ln.startswith("Traceback")]
        if hits:
            return hits[-1][:400]
        fallback = fallback or (lines[-1][:400] if lines else "")
    return fallback


def _read(path: str):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def build_report(work: str, verdict: str, facts: dict) -> dict:
    out = os.path.join(work, "out")
    levels = {}
    for path in sorted(glob.glob(os.path.join(out, "smoke_level_*.json")), key=os.path.getmtime):
        try:
            with open(path, encoding="utf-8") as f:
                lv = json.load(f)
            if lv.get("attempt") == facts.get("attempt"):          # an earlier start of the same run id left its own
                levels[lv["level"]] = lv
        except (OSError, ValueError, KeyError):
            pass
    peak = _read(os.path.join(out, "gpu_mem_peak.txt"))
    return dict(schema=SCHEMA, verdict=verdict, passed=verdict == "PASS", **facts,
                server_version=_read(os.path.join(out, "server_version.txt")), levels=levels,
                peak_gpu_memory=peak, server_error=None if verdict == "PASS" else (server_error(work) or None))


def text(rep: dict) -> str:
    g = lambda k, d="-": rep.get(k) if rep.get(k) not in (None, "") else d      # noqa: E731
    lines = [f"serve smoke: {g('model_hf')} served as {g('model_name')}" + (f" (profile {rep['profile']}, weights {g('weights')})" if rep.get("profile") else ""),
             f"  layout            {g('servers')} server(s) x tensor parallel {g('tensor_parallel')}, context {g('max_model_len')}",
             f"  server            {g('server_version', 'not installed (simulation)' if rep.get('stub') == '1' else 'not installed')}"]
    for name, lv in rep["levels"].items():
        written = "-" if lv["calls_taken_as_written"] is None else f"{100 * lv['calls_taken_as_written']:.1f} %"
        speed = "-" if lv["tokens_per_second_per_stream"] is None else f"{lv['tokens_per_second_per_stream']} per second per stream"
        lines += [f"  thinking {name}",
                  f"    server default  {lv.get('template_kwargs') or '(none)'}; sent with every request {json.dumps(lv['sent'])}",
                  f"    load            {lv.get('serve_seconds', '-')} s" + (f" ({lv['serve_status']})" if lv.get("serve_status") else ""),
                  f"    episodes        {lv['completed']} of {lv['episodes']} completed, {lv['endpoint_errors']} endpoint error(s); passes {lv['passed']} of {lv['completed']}",
                  f"    tool calls      {lv['tool_calls']}, taken as written {written}; a call round-trips in {lv['round_trip_episodes']} episode(s); "
                  f"replies cut in {lv['cut_reply_episodes']} episode(s)",
                  f"    tokens          {lv['completion_tokens']} completion ({lv['reasoning_tokens']} reasoning{', estimated' if lv['tokens_estimated'] else ''}), {speed}"]
        if lv.get("problem"):
            lines.append(f"    FAILED          {lv['problem']}")
    lines.append(f"  {g('peak_gpu_memory', 'peak GPU memory: not measured' + (' (simulation)' if rep.get('stub') == '1' else ''))}")
    if rep.get("server_error"):
        lines.append(f"  server error      {rep['server_error']}")
    lines.append("SERVE SMOKE PASS" if rep["passed"] else f"SERVE SMOKE {rep['verdict']}")
    return "\n".join(lines)


def _pairs(items) -> dict:
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        out[k] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("level")
    lv.add_argument("--records", required=True)
    lv.add_argument("--level", required=True)
    lv.add_argument("--out", required=True)
    lv.add_argument("--written-min", type=float, default=0.5)
    lv.add_argument("--set", action="append", metavar="KEY=VALUE", help="a fact the job measured, stored with the level")
    er = sub.add_parser("error")
    er.add_argument("--work", required=True)
    rp = sub.add_parser("report")
    rp.add_argument("--work", required=True)
    rp.add_argument("--verdict", required=True, help='"PASS" or "FAIL <stage>: <reason>"')
    rp.add_argument("--set", action="append", metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    if a.cmd == "error":
        print(server_error(a.work))
        return 0
    if a.cmd == "level":
        facts = level_facts(_records(a.records))
        problem = level_problem(facts, a.written_min)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(dict(level=a.level, **_pairs(a.set), **facts, problem=problem), f, indent=1)
        print(f"FAIL {problem}" if problem else f"OK {facts['completed']} episode(s), {facts['tool_calls']} tool call(s), "
              f"taken as written {facts['calls_taken_as_written']}, passes {facts['passed']}")
        return 1 if problem else 0
    rep = build_report(a.work, a.verdict, _pairs(a.set))
    with open(os.path.join(a.work, "out", "serve_smoke_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    print(text(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
