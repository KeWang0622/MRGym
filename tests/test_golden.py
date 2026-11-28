"""Golden digests of the engine (``tests/golden/engine_digests.json``; contents: ``tests/golden_cases.py``).

Two modes, printed in the header of the test run. On the stack the file was recorded on every image and every noisy
scan is compared bit for bit (sha256). On any other numpy / scipy / machine the 8 x 8 block fingerprints must agree
within ``REPLAY_RTOL`` (NumPy promises no bit-identical results across builds), and prices must still be equal; the
last lines of the test run then list what was compared that way. ``python tools/golden.py --check`` follows the same
two modes (``golden_cases.compare_engine``, ``compare_tasks``; tested at the end of this file).

A failure means one of two things, and the message says which:
  * ``ENGINE_VERSION`` was bumped and the file was not regenerated  ->  ``python tools/golden.py --write``
  * scan data or prices moved under an unchanged ``ENGINE_VERSION``  ->  bump it, then regenerate
"""
import copy
import importlib.util
import os

import numpy as np
import pytest

import golden_cases as G
import mrgym
from mrgym.scanner import kspace, session

GOLDEN = G.load(G.ENGINE_FILE)
MODE = G.mode(GOLDEN["stack"])[0] if GOLDEN else None
SILENT = ("scan data moved while ENGINE_VERSION is still {v}: bump ENGINE_VERSION in src/mrgym/scanner/session.py, then run "
          "`python tools/golden.py --write`")


def _same(got: dict, want: dict, what: str):
    assert got["shape"] == want["shape"], f"{what}: shape {got['shape']} != {want['shape']}; " + SILENT.format(v=GOLDEN["engine"])
    if MODE == "bit-exact":
        assert got["sha256"] == want["sha256"], f"{what}: " + SILENT.format(v=GOLDEN["engine"])
    else:
        assert session.fingerprints_close(got["fingerprint"], want["fingerprint"]), f"{what} (tolerance mode): " + SILENT.format(v=GOLDEN["engine"])
        G.TOLERANCE_NOTES.append(f"{what}: 8 x 8 block fingerprint within {session.REPLAY_RTOL:g}, not the sha256")


def test_the_file_was_recorded_on_this_engine_version():
    assert GOLDEN, "tests/golden/engine_digests.json is missing: run `python tools/golden.py --write`"
    assert GOLDEN["engine"] == mrgym.ENGINE_VERSION, (
        f"ENGINE_VERSION is {mrgym.ENGINE_VERSION}, the golden digests were recorded on {GOLDEN['engine']}: "
        "run `python tools/golden.py --write`")
    assert MODE in ("bit-exact", "tolerance")


def test_the_file_covers_every_sequence_phantom_and_field():
    assert sorted(GOLDEN["images"]) == sorted(G.image_keys()) and len(G.image_keys()) == 6 * 3 * 2 + len(G.VARIANTS) + len(G.VARIANTS_0_3)
    assert {v.get("excitation") for v in G.VARIANTS.values()} >= {"nonselective"} and len(G.VARIANTS) >= 6 + 3
    # engine 0.3.0: fat saturation on a phantom that holds fat, partial Fourier, each of the four adjustments
    said = [set(v) for v in G.VARIANTS_0_3.values()]
    assert any("fat_sat" in v for v in said) and any("partial_fourier" in v for v in said)
    assert set(mrgym.scanner.console.ADJUSTMENTS) <= set().union(*said)
    assert any(c["fat"] for c in mrgym.scanner.world.make_world(G.SEED, dict(G.WORLD_SPECS["qa_oil"], n=64))["tissues"].values())
    assert set(G.PROTOCOLS) == set(mrgym.scanner.console.SEQUENCES)
    assert len(GOLDEN["noisy"]) == len(G.PROTOCOLS) + 2 and len(GOLDEN["prices"]) == len(G.PRICE_GRID)


@pytest.mark.parametrize("key", G.image_keys())
def test_noise_free_image(key):
    _same(G.image_case(key), GOLDEN["images"][key], key)


def test_noisy_scans_and_the_log_chain():
    got = G.noisy_session()
    assert list(got) == list(GOLDEN["noisy"]) or sorted(got) == sorted(GOLDEN["noisy"])
    for key in got:
        if key != "chain_head":
            _same(got[key], GOLDEN["noisy"][key], "noisy " + key)
    assert got["0:spgr"]["sha256"] != GOLDEN["images"]["qa/3.0T/spgr"]["sha256"]          # noise was added
    assert got["2:se"]["sha256"] != got["6:se"]["sha256"]                                 # a repeated scan draws new noise
    if MODE == "bit-exact":
        assert got["chain_head"] == GOLDEN["noisy"]["chain_head"], "the scanner log changed: " + SILENT.format(v=GOLDEN["engine"])


def test_prices_are_equal_on_every_stack():
    assert G.prices() == GOLDEN["prices"], "a scan costs something else: " + SILENT.format(v=GOLDEN["engine"])


def test_a_changed_image_is_detected_in_both_modes():
    """The comparison itself: one block 0.1 % brighter must fail, in tolerance mode too."""
    want = GOLDEN["images"]["qa/3.0T/se"]
    moved = dict(want, sha256="0" * 64, fingerprint=[[v * (1.001 if i == 27 else 1.0) for i, v in enumerate(row)] for row in want["fingerprint"]])
    with pytest.raises(AssertionError, match="bump ENGINE_VERSION"):
        _same(moved, want, "moved")
    assert not session.fingerprints_close(moved["fingerprint"], want["fingerprint"])
    assert session.fingerprints_close([[v * (1 + 1e-6) for v in row] for row in want["fingerprint"]], want["fingerprint"])


# ------------------------------------------------------------------ the two ways `python tools/golden.py --check` compares
def _tool():
    """``tools/golden.py`` as a module (it is a script beside the package, not part of it)."""
    spec = importlib.util.spec_from_file_location("golden_tool", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "golden.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _moved(fingerprint, factor, block=27):
    return [[v * (factor if i == block else 1.0) for i, v in enumerate(row)] for row in fingerprint]


def test_the_stored_files_compared_bit_for_bit_and_within_the_tolerance():
    """``golden_cases.compare_engine`` and ``compare_tasks``, which ``tools/golden.py --check`` prints: a real change is a
    change in both modes; a hash over scan data that differs alone is a change bit for bit and a counted note within
    the tolerance, where the fingerprint beside it is what is compared."""
    tasks = G.load(G.TASK_FILE)
    for how in ("bit-exact", "tolerance"):
        res = G.compare_engine(GOLDEN, copy.deepcopy(GOLDEN), how)
        assert (res["changed"], res["new"], res["gone"], res["digests_differ"]) == ([], [], [], []) and res["largest"] == 0.0, how
        assert G.compare_tasks(tasks, copy.deepcopy(tasks), how) == dict(changed=[], new=[], gone=[], digests_differ=[])
    n_fingerprints = sum(k.endswith(".fingerprint") or ".fingerprint." in k for k in G.flat({k: GOLDEN[k] for k in G.SECTIONS}))
    assert G.compare_engine(GOLDEN, GOLDEN, "tolerance")["compared"] == n_fingerprints >= 54 + 7 + 24 + 5 + 8 + 4 * len(G.WORLD_MAPS)
    assert G.compare_engine(GOLDEN, GOLDEN, "bit-exact")["compared"] == 0

    def engine(change):
        new = copy.deepcopy(GOLDEN)
        change(new)
        return {how: G.compare_engine(GOLDEN, new, how) for how in ("bit-exact", "tolerance")}
    key = "qa/3.0T/se"
    # the last bits of the data: another sha256, the same fingerprint
    res = engine(lambda d: d["images"][key].update(sha256="0" * 64))
    assert res["bit-exact"]["changed"] == [f"images.{key}.sha256"] and res["bit-exact"]["digests_differ"] == []
    assert res["tolerance"]["changed"] == [] and res["tolerance"]["digests_differ"] == [f"images.{key}.sha256"]
    # the same with a fingerprint that moved by a millionth of the largest block: inside REPLAY_RTOL
    res = engine(lambda d: d["images"][key].update(sha256="0" * 64, fingerprint=[[v * (1 + 1e-6) for v in row] for row in d["images"][key]["fingerprint"]]))
    assert res["bit-exact"]["changed"] == [f"images.{key}.fingerprint", f"images.{key}.sha256"]
    assert res["tolerance"]["changed"] == [] and 0.9e-6 < res["tolerance"]["largest"] < 1.1e-6
    # a real change of the data, one block of 64 brighter by 0.1 %: a change in both modes
    for section, name in (("images", key), ("noisy", "2:se"), ("design", next(k for k in GOLDEN["design"] if not k.endswith("chain_head")))):
        res = engine(lambda d, s=section, n=name: d[s][n].update(sha256="0" * 64, fingerprint=_moved(d[s][n]["fingerprint"], 1.001)))
        assert f"{section}.{name}.fingerprint" in res["bit-exact"]["changed"] and res["tolerance"]["changed"] == [f"{section}.{name}.fingerprint"], section
        assert res["tolerance"]["digests_differ"] == [f"{section}.{name}.sha256"] and res["tolerance"]["largest"] > session.REPLAY_RTOL
    core = next(iter(GOLDEN["core"]["images"]))
    res = engine(lambda d: d["core"]["images"][core].update(fingerprint=_moved(d["core"]["images"][core]["fingerprint"], 1.001)))
    assert res["bit-exact"]["changed"] == res["tolerance"]["changed"] == [f"core.images.{core}.fingerprint"]
    res = engine(lambda d: d["worlds"]["abdomen"]["fingerprint"].update(b0_hz=_moved(d["worlds"]["abdomen"]["fingerprint"]["b0_hz"], 1.01,
                 block=max(range(64), key=lambda i: abs(d["worlds"]["abdomen"]["fingerprint"]["b0_hz"][0][i])))))
    assert res["bit-exact"]["changed"] == res["tolerance"]["changed"] == ["worlds.abdomen.fingerprint.b0_hz"]
    # what is no hash over scan data is compared for equality in both modes: a shape, a price, a header line, a world's tissue table
    price = next(iter(GOLDEN["prices"]))
    for change, said in ((lambda d: d["images"][key].update(shape=[1, 64, 65]), f"images.{key}.shape"),
                         (lambda d: d["prices"][price].update(scan_s=d["prices"][price]["scan_s"] + 0.01), f"prices.{price}.scan_s"),
                         (lambda d: d["core"]["prices"]["fse"].update(header="another line"), "core.prices.fse.header"),
                         (lambda d: d["worlds"]["qa"].update(text_sha256="0" * 64), "worlds.qa.text_sha256")):
        res = engine(change)
        assert res["bit-exact"]["changed"] == res["tolerance"]["changed"] == [said] and res["tolerance"]["digests_differ"] == [], said
    # a chain head covers the sha256 of every scan of its session: compared on the recorded stack only, and named elsewhere
    res = engine(lambda d: d["noisy"].update(chain_head="0" * 64))
    assert res["bit-exact"]["changed"] == ["noisy.chain_head"] and (res["tolerance"]["changed"], res["tolerance"]["digests_differ"]) == ([], ["noisy.chain_head"])
    # a case that was added or removed is never inside a tolerance
    res = engine(lambda d: d["images"].pop(key))
    assert all(len(r["gone"]) == 3 and not r["changed"] for r in res.values())

    def task(change):
        new = copy.deepcopy(tasks)
        change(new["ids"]["Scanner/NoWrap-v1"])
        return {how: G.compare_tasks(tasks, new, how) for how in ("bit-exact", "tolerance")}
    pre = "ids.Scanner/NoWrap-v1."
    for change, said in ((lambda t: t["levels"]["2"].update(statement=t["levels"]["2"]["statement"] + " "), "levels.2.statement"),
                         (lambda t: t["episode"].update(reward=0.0), "episode.reward"), (lambda t: t["episode"].update(passed=False), "episode.passed"),
                         (lambda t: t["episode"].update(steps=t["episode"]["steps"] + 1), "episode.steps"),
                         (lambda t: t["episode"].update(used_s=t["episode"]["used_s"] + 0.5), "episode.used_s"),
                         (lambda t: t["card"].update(deliver="something else"), "card.deliver")):
        res = task(change)
        assert res["bit-exact"]["changed"] == res["tolerance"]["changed"] == [pre + said] and res["tolerance"]["digests_differ"] == [], said
    for leaf in ("chain_head", "texts_sha256"):
        res = task(lambda t, leaf=leaf: t["episode"].update({leaf: "0" * 64}))
        assert res["bit-exact"]["changed"] == [pre + "episode." + leaf]
        assert (res["tolerance"]["changed"], res["tolerance"]["digests_differ"]) == ([], [pre + "episode." + leaf])


@pytest.mark.parametrize("how", ["bit-exact", "tolerance"])
def test_scan_data_that_really_changed_fails_the_comparison_on_this_stack(how, monkeypatch):
    """A change injected into the engine itself, not into a digest: every image the engine returns is 0.1 % brighter in
    one eighth of its rows, the eighth that crosses the object. The comparison of ``tools/golden.py --check`` and of
    ``_same`` above reports it, bit for bit and within the tolerance; the unchanged engine passes the way this stack
    compares. (The tolerance is a fraction of the largest block of an image: the same 0.1 % in the empty rows at the edge
    of this image is a change bit for bit and lies inside the tolerance, as a replay of the scanner log would find it.)"""
    key, scan = "qa/3.0T/se", kspace.Engine.scan
    fresh = G.image_case(key)
    assert G.compare_engine(dict(images={key: GOLDEN["images"][key]}), dict(images={key: fresh}), MODE)["changed"] == []

    def brighter(self, protocol, *args, **kw):
        res = scan(self, protocol, *args, **kw)
        images = np.array(res["images"])
        ny = images.shape[-2]
        images[..., rows * ny // 8:(rows + 1) * ny // 8, :] *= 1.001
        return dict(res, images=images)
    rows = 3                                                             # of the eight bands of rows, the one with the brightest block
    assert max(range(64), key=lambda i: GOLDEN["images"][key]["fingerprint"][0][i]) // 8 == rows
    monkeypatch.setattr(kspace.Engine, "scan", brighter)
    G._ENGINES.clear()
    moved = G.image_case(key)
    monkeypatch.undo()
    G._ENGINES.clear()
    res = G.compare_engine(dict(images={key: GOLDEN["images"][key]}), dict(images={key: moved}), how)
    assert f"images.{key}.fingerprint" in res["changed"], how
    assert (f"images.{key}.sha256" in res["changed"]) == (how == "bit-exact") and moved["sha256"] != fresh["sha256"]
    assert not session.fingerprints_close(moved["fingerprint"], GOLDEN["images"][key]["fingerprint"])
    with pytest.raises(AssertionError, match="bump ENGINE_VERSION"):
        _same(moved, GOLDEN["images"][key], key)                         # the way this stack compares
    rows = 0                                                             # the empty rows at the edge: seen bit for bit, inside the tolerance
    monkeypatch.setattr(kspace.Engine, "scan", brighter)
    G._ENGINES.clear()
    edge = G.image_case(key)
    monkeypatch.undo()
    G._ENGINES.clear()
    res = G.compare_engine(dict(images={key: GOLDEN["images"][key]}), dict(images={key: edge}), how)
    assert edge["sha256"] != fresh["sha256"] and (res["changed"] != []) == (how == "bit-exact")


@pytest.mark.parametrize("how", ["bit-exact", "tolerance"])
def test_the_check_of_the_tool_says_how_it_compared_and_fails_on_a_real_change(how, monkeypatch, capsys):
    """``python tools/golden.py --check`` end to end, with the fresh numbers replaced by the stored ones (computing them
    takes minutes; ``compare_engine`` on fresh data is the test above): exit 0 and the way it compared in its output;
    exit 1 for a block that is 0.1 % off in both modes; a sha256 that differs alone fails bit for bit and is counted
    within the tolerance."""
    tool, tasks = _tool(), G.load(G.TASK_FILE)
    key, state = "qa/3.0T/se", dict(engine=copy.deepcopy(GOLDEN), tasks=copy.deepcopy(tasks))
    monkeypatch.setenv("MRGYM_GOLDEN_MODE", how)
    monkeypatch.setattr(G, "engine_digests", lambda: state["engine"])
    monkeypatch.setattr(G, "task_snapshots", lambda: state["tasks"])
    assert tool.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert f"comparison: {how} (MRGYM_GOLDEN_MODE)" in out and "engine_digests: 0 changed, 0 new, 0 gone" in out and "task_snapshots: 0 changed" in out
    assert ("within REPLAY_RTOL = 0.0001, not bit for bit" in out) == (how == "tolerance") == ("within tolerance: " in out)
    # the last bits: a sha256 of scan data and the chain head of an episode
    state["engine"]["images"][key]["sha256"] = "0" * 64
    state["tasks"]["ids"]["Scanner/NoWrap-v1"]["episode"]["chain_head"] = "0" * 64
    code, out = tool.main(["--check"]), capsys.readouterr().out
    if how == "bit-exact":
        assert code == 1 and f"changed: images.{key}.sha256" in out and "changed: ids.Scanner/NoWrap-v1.episode.chain_head" in out
    else:
        assert code == 0 and f"1 sha256 digests or chain heads differ in the last bits of the data they hash: images.{key}.sha256" in out
        assert "1 digests of reference episodes differ" in out and "Scanner/NoWrap-v1.episode.chain_head" in out and "changed:" not in out
    # a real change of the data
    state["engine"]["images"][key]["fingerprint"] = _moved(state["engine"]["images"][key]["fingerprint"], 1.001)
    code, out = tool.main(["--check"]), capsys.readouterr().out
    assert code == 1 and f"changed: images.{key}.fingerprint" in out and "engine_digests.json is not current" in out
    # a statement is text: never inside a tolerance
    state["engine"] = copy.deepcopy(GOLDEN)
    state["tasks"]["ids"]["Scanner/NoWrap-v1"]["levels"]["2"]["statement"] += " "
    code, out = tool.main(["--check"]), capsys.readouterr().out
    assert code == 1 and "changed: ids.Scanner/NoWrap-v1.levels.2.statement" in out and "task_snapshots.json is not current" in out
    # --write never writes from within a tolerance, and not from another stack
    monkeypatch.setattr(G, "dump", lambda *a: pytest.fail("the tool wrote a golden file"))
    state["engine"] = dict(copy.deepcopy(GOLDEN), stack=dict(GOLDEN["stack"], numpy="0.0.0"))
    assert tool.main(["--write"]) == 1 and "refused: this is not the stack the file was recorded on" in capsys.readouterr().out
