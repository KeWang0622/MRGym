"""Write or check the golden files under ``tests/golden/`` (what they hold: ``tests/golden_cases.py``).

    python tools/golden.py --check     compare the tree with the files; exit 1 on any difference
    python tools/golden.py --write     regenerate both files

``--check`` compares in one of two ways and its first line says which. On the stack the files were recorded on
(``stack`` in ``engine_digests.json``: numpy, scipy, machine, SIMD extensions) every stored value is compared as it is,
bit for bit. On any other stack the last bits of scan data are not promised (NumPy and LAPACK promise none across
builds), so the stored 8 x 8 block fingerprint of every image is compared within ``session.REPLAY_RTOL``, the engine's
own replay tolerance; shapes, prices, header lines, statements, schemas, cards, constants, and of every reference
episode the reward, the verdict, the steps and the scan seconds are still compared for equality; a sha256 of scan data,
a chain head or the digest of an episode's observation texts that differs is counted and named, and is not a failure.
``MRGYM_GOLDEN_MODE=tolerance`` (or ``bit-exact``) forces a way.

``--write`` after an engine-version bump is the one command that brings the golden data up to date. It refuses to
change a number of ``engine_digests.json`` while ``ENGINE_VERSION`` is the one recorded in the file: scan data that
moves under an unchanged engine version is the defect the file exists to catch (bump the version in
``src/mrgym/scanner/session.py`` first). Adding cases under the same engine is allowed. It also refuses to write from
a stack other than the recorded one unless ``--new-reference-stack`` is given.

One exception, which has to be asked for and is checked: ``--write --additive-core``. The section ``core`` holds the
sequences that only a console whose card lists them serves (``console.EXTENDED``). The engine version protects stored
results; while NO registered environment has such a console, no stored gate, log, fingerprint or number of an id can
depend on those sequences, and a change of their data is not a change of the engine any result was measured on. The
flag rewrites the file when (a) every changed number lies in the section ``core`` and (b) no registered id, at any
level, has a console that lists a sequence (every id is reset once and its console card read; ``--check`` of the id
fingerprints says the same from the other side). It prints both findings; CHANGELOG.md must say why the numbers moved.

Task snapshots (instances, statements, cards, constants, reference episodes) are rewritten by ``--write`` and the
changed ids are listed: a changed snapshot of a released id needs a new ``-vN`` (CONTRIBUTING.md).
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import golden_cases as G  # noqa: E402


def consoles_with_core_sequences() -> list:
    """Registered ids (with the level) whose console card lists a sequence served from the block-list core: every id
    is made at every level and reset once."""
    import importlib

    import mrgym
    registry = importlib.import_module("mrgym.registry")
    console = importlib.import_module("mrgym.scanner.console")
    out = []
    for env_id in registry.list_envs():
        spec = registry.spec(env_id)
        for level in spec.levels:
            env = mrgym.make(env_id, level=level)
            env.reset(seed=0)
            card = env.hidden_world().get("console") or {}
            if card.get("sequences") and any(console.REGISTRY[n].serves == "core" for n in console.offered(card)):
                out.append(f"{env_id} level {level}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--new-reference-stack", action="store_true", help="record the digests of this numpy / scipy / machine")
    ap.add_argument("--additive-core", action="store_true", help="with --write: accept changed numbers of the section core under the same engine "
                                                                 "version, if no registered id has a console that lists its sequences")
    a = ap.parse_args(argv)
    if a.write == a.check:
        ap.error("give exactly one of --write, --check")

    old_e, old_t = G.load(G.ENGINE_FILE), G.load(G.TASK_FILE)
    new_e, new_t = G.engine_digests(), G.task_snapshots()
    status = 0

    # ---- engine digests
    same_engine = bool(old_e) and old_e["engine"] == new_e["engine"]
    same_stack = bool(old_e) and old_e["stack"] == new_e["stack"]
    how, why = G.mode(old_e["stack"]) if old_e else ("bit-exact", "no file")
    how = how if a.check else "bit-exact"                               # --write never rewrites within a tolerance
    res = G.compare_engine(old_e or {}, new_e, how)
    diff, added, removed = res["changed"], res["new"], res["gone"]
    print(f"engine {new_e['engine']} (file: {old_e['engine'] if old_e else 'none'}), stack {new_e['stack']['numpy']} / "
          f"{new_e['stack']['scipy']} / {new_e['stack']['machine']}"
          f"{'' if same_stack or not old_e else ' (NOT the recorded stack)'}")
    if a.check:
        print(f"comparison: {how} ({why})" + ("" if how == "bit-exact" else
              f": scan data are compared by their stored 8 x 8 block fingerprints within REPLAY_RTOL = {G.session.REPLAY_RTOL:g}, not bit for bit"))
    print(f"engine_digests: {len(diff)} changed, {len(added)} new, {len(removed)} gone")
    for k in diff[:12]:
        print("  changed:", k)
    if a.check and how == "tolerance":
        print(f"  within tolerance: {res['compared']} fingerprints, largest difference {res['largest']:.1e} of the largest block of an image; "
              f"{len(res['digests_differ'])} sha256 digests or chain heads differ in the last bits of the data they hash"
              + (": " + ", ".join(res["digests_differ"][:6]) + (" ..." if len(res["digests_differ"]) > 6 else "") if res["digests_differ"] else ""))
    if a.check:
        if not old_e or diff or added or removed or not same_engine:
            status = 1
            print("engine_digests.json is not current" + ("" if same_engine else ": the engine version moved; run --write"))
    else:
        if old_e and not same_stack and not a.new_reference_stack:
            print("refused: this is not the stack the file was recorded on (give --new-reference-stack to move it)")
            return 1
        if same_engine and same_stack and (diff or removed):
            outside = [k for k in diff + removed if not k.startswith("core.")]
            users = consoles_with_core_sequences() if a.additive_core and not outside else None
            if a.additive_core and not outside and not users:
                print(f"--additive-core: all {len(diff) + len(removed)} changed numbers lie in the section core, and no registered id has a console "
                      "that lists a sequence of it: rewritten without an engine bump (say why in CHANGELOG.md)")
            else:
                if a.additive_core:
                    print("--additive-core does not apply: " + (f"numbers outside the section core changed ({', '.join(outside[:4])})" if outside
                                                                else f"these ids have a console that lists the sequences: {', '.join(users)}"))
                print(f"refused: scan data or prices changed while ENGINE_VERSION is still {new_e['engine']}. Bump it in "
                      "src/mrgym/scanner/session.py (and add an 'Engine' line to CHANGELOG.md), then run --write again.")
                return 1
        G.dump(G.ENGINE_FILE, new_e)
        print("wrote", os.path.relpath(G.ENGINE_FILE, ROOT))

    # ---- task snapshots
    res = G.compare_tasks(old_t or {}, new_t, how)
    diff, added, removed = res["changed"], res["new"], res["gone"]
    ids = sorted({k.split(".")[1] for k in diff + added + removed if k.startswith("ids.")})
    print(f"task_snapshots: {len(diff)} changed, {len(added)} new, {len(removed)} gone" + (f"; ids touched: {', '.join(ids)}" if ids else ""))
    for k in diff[:20]:
        print("  changed:", k)
    if a.check and how == "tolerance":
        heads = sorted(k.split(".", 1)[1] for k in res["digests_differ"])
        print(f"  within tolerance: {len(heads)} digests of reference episodes differ (the head of the log chain covers the sha256 of the "
              "episode's scan data; the digest of the observation texts covers numbers printed from it)" + (": " + ", ".join(heads) if heads else "")
              + "; rewards, verdicts, steps and scan seconds are compared for equality")
    if a.check:
        if diff or added or removed:
            status = 1
            print("task_snapshots.json is not current")
    else:
        G.dump(G.TASK_FILE, new_t)
        print("wrote", os.path.relpath(G.TASK_FILE, ROOT))

    return status


if __name__ == "__main__":
    sys.exit(main())
