"""Run every command shown in a bash block of README.md and docs/getting-started.md, as printed, and report the exit
code and the wall time of each block.

    python tools/run_doc_commands.py                    # from the repository root, after `pip install -e .`
    python tools/run_doc_commands.py --list             # the blocks, without running them
    python tools/run_doc_commands.py --markdown

A block runs as one shell script (``bash -e``) in the repository root, so a variable set on one line is there on the
next. The three set-up lines (`git clone`, `cd MRGym`, `pip install -e .`) are not run: the script is started from an
installed checkout. Commands read standard input from an empty stream, so the interactive console (`mrgym play`)
opens and closes. What the commands write goes to ``runs/`` and ``mrgym_out/``, which git ignores. Exits 1 if any
block fails. The whole run takes about ten minutes of one core (``mrgym validate``, ``mrgym timing`` and the generator
check are the long ones).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETUP = ("git clone ", "cd MRGym", "pip install -e .")
PAGES = ("README.md", os.path.join("docs", "getting-started.md"))


def blocks(path: str) -> list[str]:
    """The bash blocks of a page, each as the script that is run: comment lines and set-up lines dropped."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    out = []
    for block in re.findall(r"```bash\n(.*?)```", text, re.S):
        lines = [ln for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith(SETUP)]
        if lines:
            out.append("\n".join(lines))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", nargs="+", default=[os.path.join(ROOT, p) for p in PAGES])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args(argv)
    env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    rows, failed, seen = [], 0, set()
    for path in a.file:
        for script in blocks(path):
            if script in seen:                                           # a block shown on both pages runs once
                continue
            seen.add(script)
            first = script.splitlines()[0] + (f"  (+ {script.count(chr(10))} lines)" if "\n" in script else "")
            if a.list:
                rows.append((os.path.relpath(path, ROOT), first, "-", ""))
                continue
            t0 = time.time()
            p = subprocess.run(["bash", "-e", "-c", script], cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            rows.append((os.path.relpath(path, ROOT), first, str(p.returncode), f"{time.time() - t0:.1f}"))
            if p.returncode:
                failed += 1
                sys.stderr.write(f"FAILED ({os.path.relpath(path, ROOT)}): {script}\n{p.stderr.decode(errors='replace')[-2000:]}\n")
    if a.markdown:
        print("| Page | Block | Exit | Seconds |\n|---|---|---:|---:|")
        for page, c, e, s in rows:
            print(f"| {page} | `{c}` | {e} | {s} |")
    else:
        for page, c, e, s in rows:
            print(f"{e:>4s} {s:>7s} s  {page}: {c}")
    print(f"{len(rows) - failed} of {len(rows)} blocks ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
