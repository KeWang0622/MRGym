"""Model profiles of the node scripts: what it takes to serve one open-weight model and to ask it for a reply.

    python integrations/verl/mrgym_verl/profiles.py list
    python integrations/verl/mrgym_verl/profiles.py table                       # the profiles as a table, with what is unverified
    python integrations/verl/mrgym_verl/profiles.py check                       # exit 1 when the file breaks one of its rules
    python integrations/verl/mrgym_verl/profiles.py shell <profile> [--reasoning LEVEL] [--weights VARIANT]
    python integrations/verl/mrgym_verl/profiles.py level <profile> <LEVEL>

The data is ``integrations/verl/node/models.json``. Per model it holds the Hugging Face id, the served name, the
server environment (package and version, in a folder of its own where it is not the pinned one), the tool-call and
reasoning parsers, how each thinking level is set (an argument of the chat template that the server applies by
default, or a field of every request), the layout on one node of 8 cards per weight variant, the context to ask
for, and the sampler that is sent with every request in thinking and in non-thinking mode. Every value names the
references it was read from (URL and date); a value no source states is the string ``unverified``.

``shell`` prints assignments for ``node/lib.sh`` (``load_profile``). A variable that the job already set keeps its
value, so one setting of a profile can be overridden by naming it. ``level`` prints the assignments that depend on
the thinking level, unconditionally: the serve smoke walks over levels with it.

Standard library only: the node scripts run this file with the image's interpreter, before any environment exists.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys

SCHEMA = "mrgym-model-profiles/1"
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "node", "models.json")
UNVERIFIED = "unverified"
FIRST_PORT = 8000
REQUIRED = ("hf_id", "served_name", "architecture", "server_env", "server_min_version", "tool_call_parser", "reasoning_parser",
            "trust_remote_code", "max_model_len", "context_native", "thinking", "serve", "weights", "sampling", "sources", "unverified", "note")
SOURCED = ("server_env", "tool_call_parser", "reasoning_parser", "trust_remote_code", "max_model_len", "thinking", "serve", "weights")
SAMPLER_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")
RESERVED = ("model", "messages", "tools", "max_tokens", "max_completion_tokens", "stream", "n")     # request fields the harness owns


class ProfileError(ValueError):
    pass


def load(path: str | None = None) -> dict:
    with open(path or PATH, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema") != SCHEMA:
        raise ProfileError(f"{path or PATH}: schema {data.get('schema')!r}, expected {SCHEMA!r}")
    return data


def names(data: dict | None = None) -> list[str]:
    return sorted((data or load())["profiles"])


def compact(obj) -> str:
    """JSON as it is written on a server command line: no spaces (the form the stored runs used)."""
    return json.dumps(obj, separators=(",", ":"))


def resolve(name: str, reasoning: str | None = None, weights: str | None = None, data: dict | None = None) -> dict:
    """Everything the scripts need for profile ``name`` at one thinking level and one weight variant, as flat values."""
    data = data or load()
    if name not in data["profiles"]:
        raise ProfileError(f"no model profile {name!r}; profiles: {', '.join(names(data))}")
    p = data["profiles"][name]
    levels = p["thinking"]["levels"]
    level = reasoning or p["thinking"]["default"]
    if level not in levels:
        raise ProfileError(f"profile {name!r} has no thinking level {level!r}; levels: {', '.join(levels)}")
    variant = weights or p["weights"]["default"]
    if variant == "default" or variant not in p["weights"]:
        raise ProfileError(f"profile {name!r} has no weight variant {variant!r}; variants: {', '.join(k for k in p['weights'] if k != 'default')}")
    w, env = p["weights"][variant], data["server_envs"][p["server_env"]]
    mode = "non_thinking" if level == "off" else "thinking"
    sampler = p["sampling"][mode]
    verified = sampler != UNVERIFIED
    sampler = dict(sampler) if verified else {"temperature": 1.0}          # no stated sampler: the calibration's own temperature, nothing else
    request = dict(levels[level].get("request") or {})
    kwargs = levels[level].get("chat_template_kwargs")
    return dict(profile=name, hf_id=w["hf_id"], served_name=p["served_name"], weights=variant, level=level, mode=mode,
                venv=env["venv"], pip=list(env["pip"]), pip_args=list(env["pip_args"]),
                tool_call_parser=p["tool_call_parser"], reasoning_parser=p["reasoning_parser"],
                template_kwargs=compact(kwargs) if kwargs else "", request=request,
                sampler=sampler, sampler_verified=verified, temperature=sampler["temperature"],
                params={**{k: v for k, v in sampler.items() if k != "temperature"}, **request},
                servers=w["servers"], tensor_parallel=w["tensor_parallel"], gpus=list(w["gpus"]),
                ports=[FIRST_PORT + i for i in range(w["servers"])], max_model_len=p["max_model_len"],
                common_args=list(p["serve"]["common_args"]), variants=[(v["name"], list(v["args"])) for v in p["serve"]["variants"]],
                download_exclude=list(p.get("download_exclude") or []), smoke_levels=list(p["thinking"]["smoke"]))


def _level_vars(r: dict) -> dict:
    return dict(REASONING=r["level"], SERVE_TEMPLATE_KW=r["template_kwargs"], CAL_TEMPERATURE=repr(float(r["temperature"])),
                CAL_PARAMS=compact(r["params"]) if r["params"] else "")


def shell_vars(r: dict) -> dict:
    """The variables of ``node/lib.sh`` and ``node/serve.sh`` for a resolved profile. Lists are one item per line."""
    return dict(MODEL_HF=r["hf_id"], MODEL_NAME=r["served_name"], PROFILE_WEIGHTS=r["weights"],
                VLLM_TP=str(r["tensor_parallel"]), VLLM_MAXLEN=str(r["max_model_len"]),
                SERVE_PORTS=" ".join(map(str, r["ports"])), SERVE_GPUS=" ".join(r["gpus"]),
                SERVE_VENV_NAME=r["venv"], SERVE_PIP="\n".join(r["pip"]), SERVE_PIP_ARGS="\n".join(r["pip_args"]),
                SERVE_TOOL_PARSER=r["tool_call_parser"], SERVE_REASONING_PARSER=r["reasoning_parser"],
                SERVE_COMMON_ARGS="\n".join(r["common_args"]), SERVE_VARIANTS=" ".join(v for v, _ in r["variants"]),
                SERVE_VARIANT_ARGS="\n".join(f"{v}\t{a}" for v, args in r["variants"] for a in args),
                HF_EXCLUDE="\n".join(r["download_exclude"]), SMOKE_LEVELS=" ".join(r["smoke_levels"]), **_level_vars(r))


def fixed_vars(r: dict) -> dict:
    """What the profile itself says, whatever the job overrides: a rehearsal that serves a stand-in under another name
    prints the command line of the node with these."""
    return dict(PROFILE_HF=r["hf_id"], PROFILE_SERVED_NAME=r["served_name"])


def shell_lines(variables: dict, force: bool = False) -> list[str]:
    """``NAME=value`` lines for ``eval``; without ``force`` a variable that is already set (also to nothing) is kept."""
    out = []
    for k, v in variables.items():
        assign = f"{k}={shlex.quote(v)}"
        out.append(f"{assign}; export {k}" if force else f'[ -n "${{{k}+x}}" ] || {assign}; export {k}')
    return out


def check(data: dict | None = None) -> list[str]:
    """The rules of the file; an empty list when it keeps them."""
    data = data or load()
    refs, envs, bad = data.get("references") or {}, data.get("server_envs") or {}, []
    for key, ref in refs.items():
        if not (isinstance(ref.get("url"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ref.get("read")))):
            bad.append(f"reference {key}: needs a url and the date it was read")
    for key, env in envs.items():
        if not (re.fullmatch(r"[A-Za-z0-9_.-]+", str(env.get("venv"))) and env.get("pip") and isinstance(env.get("pip_args"), list)):
            bad.append(f"server environment {key}: needs venv (a folder name), pip and pip_args")
    for name, p in (data.get("profiles") or {}).items():
        say = lambda text, name=name: bad.append(f"{name}: {text}")      # noqa: E731
        missing = [k for k in REQUIRED if k not in p]
        if missing:
            say(f"missing {missing}")
            continue
        if p["server_env"] not in envs:
            say(f"unknown server environment {p['server_env']!r}")
        for field in SOURCED + (("sampling",) if any(v != UNVERIFIED for v in p["sampling"].values()) else ()):
            cited = p["sources"].get(field) or []
            if not cited or any(c not in refs for c in cited):
                say(f"{field} names no known reference")
        if p["server_min_version"] != UNVERIFIED and not p["sources"].get("server_min_version"):
            say("server_min_version names no reference")
        th = p["thinking"]
        if th["default"] not in th["levels"] or not th["smoke"] or any(lv not in th["levels"] for lv in th["smoke"]):
            say("thinking.default and thinking.smoke must be levels of the profile")
        for lv, how in th["levels"].items():
            if set(how) - {"chat_template_kwargs", "request"} or not how:
                say(f"thinking level {lv}: chat_template_kwargs and / or request")
            if set(how.get("request") or {}) & set(RESERVED + SAMPLER_KEYS):
                say(f"thinking level {lv}: request names a field of the harness or of the sampler")
        if set(p["sampling"]) != {"thinking", "non_thinking"}:
            say("sampling needs thinking and non_thinking")
        for mode, s in p["sampling"].items():
            if s == UNVERIFIED:
                continue
            if not isinstance(s, dict) or "temperature" not in s or set(s) - set(SAMPLER_KEYS) or not all(isinstance(v, (int, float)) for v in s.values()):
                say(f"sampling.{mode}: numbers under {SAMPLER_KEYS}, with a temperature")
        if "off" in th["levels"] and p["sampling"]["non_thinking"] == UNVERIFIED and not any("sampling" in u for u in p["unverified"]):
            say("sampling.non_thinking is unverified and not listed")
        variants = [k for k in p["weights"] if k != "default"]
        if p["weights"].get("default") not in variants:
            say("weights.default must name a variant")
        for k in variants:
            w = p["weights"][k]
            if not (isinstance(w.get("hf_id"), str) and isinstance(w.get("servers"), int) and isinstance(w.get("tensor_parallel"), int)
                    and len(w.get("gpus") or []) == w["servers"] and all(len(g.split(",")) == w["tensor_parallel"] for g in w["gpus"])):
                say(f"weights.{k}: hf_id, servers, tensor_parallel and one GPU list of that size per server")
            elif len({g for gs in w["gpus"] for g in gs.split(",")}) != w["servers"] * w["tensor_parallel"]:
                say(f"weights.{k}: a GPU is given to two servers")
        serve = p["serve"]
        seen = [v.get("name") for v in serve.get("variants") or []]
        if not seen or len(set(seen)) != len(seen) or not all(re.fullmatch(r"[a-z0-9_]+", str(n)) for n in seen):
            say("serve.variants: at least one, with distinct names of lower-case letters, digits and _")
        for a in list(serve.get("common_args") or []) + [a for v in serve.get("variants") or [] for a in v.get("args") or []] + list(p.get("download_exclude") or []):
            if not isinstance(a, str) or not a or re.search(r"[\t\n]", a):
                say(f"argument {a!r}: a non-empty string without tab or line break")
        flag = "--trust-remote-code" in serve.get("common_args", [])
        if bool(p["trust_remote_code"]) != flag:
            say("trust_remote_code and --trust-remote-code in serve.common_args disagree")
        if not isinstance(p["unverified"], list) or not all(isinstance(u, str) for u in p["unverified"]):
            say("unverified must be a list of sentences")
        stated = json.dumps({k: v for k, v in p.items() if k not in ("unverified", "note", "sources")})
        if UNVERIFIED in stated and not p["unverified"]:
            say("holds an unverified value and lists none")
    return bad


def _sampler_text(s) -> str:
    if s == UNVERIFIED:
        return UNVERIFIED
    short = dict(temperature="T", top_p="top-p", top_k="top-k", presence_penalty="presence", min_p="min-p", repetition_penalty="repetition",
                 frequency_penalty="frequency")
    return " ".join(f"{short[k]} {v}" for k, v in s.items())


def _switch_text(levels: dict) -> str:
    out = []
    for lv, how in levels.items():
        where = [f"template {compact(how['chat_template_kwargs'])}"] if how.get("chat_template_kwargs") else []
        where += [f"request {compact(how['request'])}"] if how.get("request") else []
        out.append(f"{lv}: " + " + ".join(where))
    return "; ".join(out)


def table(data: dict | None = None) -> str:
    data = data or load()
    rows = ["| Profile | Model | Server | Tool / reasoning parser | Thinking levels | Servers x tensor parallel (weights) | Context asked | Sampler: thinking / non-thinking | Unverified |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, p in data["profiles"].items():
        env = data["server_envs"][p["server_env"]]
        server = " ".join(env["pip"] + env["pip_args"]) + (f" (from {p['server_min_version']})" if p["server_min_version"] != UNVERIFIED else " (no release)")
        layout = ", ".join(f"{w['servers']} x {w['tensor_parallel']} ({k}: `{w['hf_id']}`)" for k, w in p["weights"].items() if k != "default")
        rows.append(f"| `{name}` | `{p['hf_id']}` | {server} | `{p['tool_call_parser']}` / `{p['reasoning_parser']}`"
                    f"{', trust_remote_code' if p['trust_remote_code'] else ''} | {_switch_text(p['thinking']['levels'])} | {layout} | {p['max_model_len']} | "
                    f"{_sampler_text(p['sampling']['thinking'])} / {_sampler_text(p['sampling']['non_thinking'])} | {len(p['unverified'])} item(s) |")
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("list", "table", "check"):
        sub.add_parser(cmd)
    s = sub.add_parser("shell")
    s.add_argument("profile")
    s.add_argument("--reasoning", default="")
    s.add_argument("--weights", default="")
    lv = sub.add_parser("level")
    lv.add_argument("profile")
    lv.add_argument("reasoning")
    lv.add_argument("--weights", default="")
    u = sub.add_parser("unverified")
    u.add_argument("profile", nargs="?")
    a = ap.parse_args(argv)
    try:
        data = load()
        if a.cmd == "list":
            print("\n".join(names(data)))
        elif a.cmd == "table":
            print(table(data))
        elif a.cmd == "check":
            bad = check(data)
            print("\n".join(bad) if bad else f"{len(data['profiles'])} profile(s) keep the rules of the file")
            return 1 if bad else 0
        elif a.cmd == "unverified":
            for name in [a.profile] if a.profile else names(data):
                for item in data["profiles"][name]["unverified"]:
                    print(f"{name}: {item}")
        elif a.cmd == "shell":
            r = resolve(a.profile, a.reasoning or None, a.weights or None, data)
            print("\n".join(shell_lines(shell_vars(r)) + shell_lines(fixed_vars(r), force=True)))
        else:
            print("\n".join(shell_lines(_level_vars(resolve(a.profile, a.reasoning, a.weights or None, data)), force=True)))
    except (ProfileError, OSError, ValueError, KeyError) as e:
        print(f"model profile: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
