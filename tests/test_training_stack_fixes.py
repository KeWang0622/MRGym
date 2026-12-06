"""The training scripts and the readout after the review of 2026-11-29.

Each test states what failed before. Nothing here needs a GPU or verl: the checkpoint store, the stop rules, the
readout, the commitment and the token budget are plain Python; the entry scripts are run to their bootstrap.
"""
import gzip
import json
import os
import shutil
import subprocess
import sys

import pytest

import mrgym

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTER = os.path.join(ROOT, "integrations", "verl")
if not os.path.isdir(ADAPTER):
    pytest.skip("the tests are not running from a checkout of the repository", allow_module_level=True)
sys.path.insert(0, ADAPTER)

from mrgym_verl import budget, commit, instances, readout, smokecheck, stoprules, store  # noqa: E402

RESULTS = os.path.join(ROOT, "docs", "experiments", "27b", "results")
NODE = os.path.join(ADAPTER, "node")
NOWRAP, NULL = "Scanner/NoWrap-v1", "Scanner/NullTissue-v0"


def _rows(name):
    return stoprules.load(os.path.join(RESULTS, name))


# ---------------------------------------------------------------------------------------------- 5. the futility rule
PLANNED = dict(v07=60, v09=48, v11=60, v13=110, v17=60, v18=60, v19=60)             # TOTAL_STEPS of the stored runs


@pytest.fixture(scope="module")
def replays():
    return {run: stoprules.futility_replay(_rows(f"episodes_{run}.jsonl.gz"), dict(total_steps=total)) for run, total in PLANNED.items()}


def test_the_old_futility_rule_fired_inside_the_flat_period_and_the_new_one_does_not(replays):
    """The review's replay: the run that learned (v17) cleared the old rule at step 30 by +0.084 against 0.05, and a run
    of another family (v19) was stopped there with +0.045. From step 50 and on the trained cells no stored run is stopped."""
    look = {r: {x["step"]: x for x in rep["looks"]} for r, rep in replays.items()}
    assert round(look["v17"][30]["pooled"]["upper"], 3) == 0.084 and round(look["v17"][20]["pooled"]["upper"], 3) == 0.055
    assert round(look["v19"][30]["pooled"]["upper"], 3) == 0.045 and replays["v19"]["old"] == 30
    assert {r: rep["old"] for r, rep in replays.items()} == dict(v07=None, v09=None, v11=None, v13=None, v17=None, v18=None, v19=30)
    assert all(rep["new"] is None for rep in replays.values())
    assert look["v19"][30]["trained"]["upper"] > 0.05                    # on its trained cells alone it was not futile at step 30 either
    # the flat period: at steps 10 to 30 the development curve of the run that learned was within noise of its start
    assert all(abs(look["v17"][s]["trained"]["diff"]) < 0.03 for s in (10, 20, 30)) and look["v17"][50]["trained"]["diff"] > 0.25


def test_futility_is_judged_on_the_trained_cells_and_from_step_50():
    assert stoprules.DEFAULTS["futility_from_step"] == 50 == stoprules.FUTILITY_FROM_STEP
    text = open(os.path.join(NODE, "train.sh")).read()
    assert 'num("FUTILITY_FROM_STEP", 50, int)' in text and "total // 2" not in text and "trained_cells=" in text
    rows = _rows("episodes_v19.jsonl.gz")
    cfg = dict(episodes_per_step=64, group_size=8, looks=6, mde=0.05, submit_min=0.40, cut_max=0.50, mixed_min=0.30, base_rate=0.30)
    old = stoprules.decide(rows, dict(cfg, futility_from_step=30))                   # the configuration the run had
    assert old["stop"] and old["rule"] == "futility" and "step 30" in old["reason"]
    new = stoprules.decide(rows, dict(cfg, trained_cells=[f"{NULL}/L0", f"{NULL}/L1"]))
    assert not new["stop"]
    look = [d for d in new["dev"] if d["step"] == 30][0]
    assert look["look_trained"]["cells"] == [f"{NULL}/L0", f"{NULL}/L1"] and 60 <= look["look_trained"]["instances"] < look["look"]["instances"]
    # the rule still stops a run that is futile where it is judged: the same log with the rule moved back to step 30 and a
    # threshold above the trained cells' upper bound
    again = stoprules.decide(rows, dict(cfg, futility_from_step=30, mde=0.10, trained_cells=[f"{NULL}/L0", f"{NULL}/L1"]))
    assert again["stop"] and again["rule"] == "futility" and "of the trained cells" in again["reason"]
    assert not stoprules.decide(rows, dict(cfg, futility_from_step=30, trained_cells=None))["dev"][1].get("look_trained")     # no cells named: as before


def test_replay_command_prints_every_stored_run(capsys):
    args = [f"{os.path.join(RESULTS, f'episodes_{run}.jsonl.gz')}:{total}" for run, total in PLANNED.items()]
    assert stoprules.main(["--replay", *args]) == 0
    out = capsys.readouterr().out
    assert out.count("old rule") == 7 and "v19: trained NullTissue-v0/L0, NullTissue-v0/L1" in out
    assert "old rule (from step 30, every dev cell): fires at step 30   | new rule (from step 50, trained cells): does not fire" in out


# ---------------------------------------------------------------------------------------------- 6. a readout is always written
def test_the_length_check_does_not_fail_a_readout_and_the_cut_share_is_a_caveat():
    """``test_trained_v09`` has 29.9 % of its episodes cut by length: the readout's check (default 20 %) failed the run after
    the whole training and no readout.json was written; the recipe's CUT_MAX=0.50 was not passed on."""
    trained, base = _rows("test_trained_v09.jsonl.gz"), _rows("test_base_v09.jsonl.gz")
    ok, why, facts = smokecheck.check("", trained, phase="test")
    assert not ok and why.startswith("context overflow") and facts["length_cut_share"] == 0.2988       # what train.sh called before
    assert smokecheck.check("", trained, phase="test", cut_max=1.01)[0]                                  # what it calls now
    text = open(os.path.join(NODE, "train.sh")).read()
    assert "--phase test --cut-max 1.01" in text and '--cut-max "${CUT_MAX:-0.20}"' in text and '--train-arms "$TRAIN_ARMS"' in text
    arms = [(NOWRAP, 1), (NOWRAP, 2), (NULL, 0), ("Scanner/PhantomQA-v0", 1)]
    r = readout.readout(base, trained, [], train_arms=arms, cut_max=0.20)
    assert r["cut_share"]["trained"] == pytest.approx(0.2988, abs=1e-4) and r["cut_share"]["limit"] == 0.20
    assert len(r["caveats"]) == 1 and "29.9 % of the held-out episodes of the trained model were cut by length" in r["caveats"][0]
    assert "caveat: 29.9 %" in readout.text_table(r)
    assert not readout.readout(base, trained, [], train_arms=arms, cut_max=0.50)["caveats"]              # under the recipe's limit: no caveat
    by = {(c["env_id"], c["level"]): c for c in r["cells"]}
    assert by[(NOWRAP, 3)]["cut_share"]["trained"] > by[(NOWRAP, 1)]["cut_share"]["trained"]             # per cell, where it bites


# ---------------------------------------------------------------------------------------------- 7. checkpoints
def _checkpoint(folder, step):
    os.makedirs(os.path.join(folder, "actor"))
    for name, size in (("actor/adapter_model.safetensors", 4000), ("actor/optim.pt", 3000), ("data.pt", 10), ("curriculum_state.json", 200)):
        with open(os.path.join(folder, name), "wb") as f:
            f.write(bytes([step]) * size)
    return folder


class _Stop(BaseException):
    pass


def _interrupted_up(monkeypatch, bucket, local, after):
    """``store.up`` of the mirror, killed after ``after`` uploads. Returns the keys that arrived, in order."""
    order, put, put_text = [], store.Store.put, store.Store.put_text

    def count(rel):
        if len(order) >= after:
            raise _Stop
        order.append(rel)
    monkeypatch.setattr(store.Store, "put", lambda self, path, rel: (count(rel), put(self, path, rel))[1])
    monkeypatch.setattr(store.Store, "put_text", lambda self, rel, text: (count(rel) if self.root.startswith(bucket) else None, put_text(self, rel, text))[1])
    try:
        store.up(store.Store(bucket), local, "remote")
    except _Stop:
        pass
    monkeypatch.undo()
    return order


@pytest.mark.parametrize("after", [0, 1, 2, 3, 4, 5, 6, 99])
def test_an_interrupted_upload_never_leaves_a_checkpoint_that_restores_incomplete(tmp_path, monkeypatch, after):
    """The review's demonstration: ``LATEST`` was uploaded before the checkpoint's files, so a preemption in between left
    a ``LATEST`` that named a folder with ``curriculum_state.json`` only, and the next start "restored" it."""
    node, bucket, fresh = (str(tmp_path / d) for d in ("node", "bucket", "fresh"))
    for step in (5, 10):
        latest = store.publish_checkpoint(_checkpoint(os.path.join(node, "run", "ckpt", f"global_step_{step}"), step), os.path.join(node, "remote", "ckpt"), step)
        assert latest["published"] and latest["files"] == 4
        if step == 5:
            assert store.up(store.Store(bucket), os.path.join(node, "remote"), "remote") == 6          # 4 files, the manifest, LATEST
    order = _interrupted_up(monkeypatch, bucket, os.path.join(node, "remote"), after)
    markers = [k for k in order if k.endswith(("LATEST", "MANIFEST.json"))]
    files = [k for k in order if k.startswith("remote/ckpt/global_step_10/") and not k.endswith("MANIFEST.json")]
    if "remote/ckpt/LATEST" in order:                                    # the marker is the last thing of the pass, after all 4 files and the manifest
        assert order[-1] == "remote/ckpt/LATEST" and len(files) == 4 and "remote/ckpt/global_step_10/MANIFEST.json" in order
    assert all(order.index(m) > max(order.index(f) for f in files) for m in markers if "global_step_10" in m or m.endswith("LATEST"))
    at_bucket = os.path.join(bucket, "remote", "ckpt")
    named = store.latest_checkpoint(at_bucket)["global_step"]
    assert named == (10 if "remote/ckpt/LATEST" in order else 5)
    assert store.incomplete(store.Store(at_bucket), f"global_step_{named}") is None                     # what LATEST names is complete at the bucket
    store.down(store.Store(os.path.join(bucket, "remote")), os.path.join(fresh, "remote"))               # a fresh node pulls the mirror ...
    step = store.restore_checkpoint(os.path.join(fresh, "remote", "ckpt"), os.path.join(fresh, "run", "ckpt"))   # ... and restores
    assert step == named
    restored = os.path.join(fresh, "run", "ckpt", f"global_step_{step}")
    for name, size in (("actor/adapter_model.safetensors", 4000), ("actor/optim.pt", 3000), ("data.pt", 10), ("curriculum_state.json", 200)):
        assert open(os.path.join(restored, name), "rb").read() == bytes([step]) * size
    assert open(os.path.join(fresh, "run", "ckpt", "latest_checkpointed_iteration.txt")).read() == str(step)


def test_restore_checks_the_manifest_and_falls_back_to_the_previous_complete_checkpoint(tmp_path, capsys):
    """Whatever order the files arrived in (a destination written by the earlier version, a file lost at the bucket): a
    checkpoint whose files are missing or short is not restored; the newest complete one is."""
    dest = str(tmp_path / "dest")
    for step in (5, 10, 15):
        store.publish_checkpoint(_checkpoint(str(tmp_path / "run" / f"global_step_{step}"), step), dest, step)
    assert store.restore_checkpoint(dest, str(tmp_path / "a")) == 15
    os.remove(os.path.join(dest, "global_step_15", "actor", "optim.pt"))                                 # a file is missing
    assert "1 of 4 file(s) of its manifest are missing or short" in store.incomplete(store.Store(dest), "global_step_15")
    assert store.restore_checkpoint(dest, str(tmp_path / "b")) == 10
    out = capsys.readouterr().out
    assert "LATEST names global_step_15" in out and "not restored" in out and "restored global_step_10" in out and "LATEST named global_step_15" in out
    with open(os.path.join(dest, "global_step_10", "actor", "adapter_model.safetensors"), "wb") as f:    # a file is short
        f.write(b"x" * 100)
    assert store.restore_checkpoint(dest, str(tmp_path / "c")) == 5
    assert open(tmp_path / "c" / "latest_checkpointed_iteration.txt").read() == "5"
    shutil.rmtree(os.path.join(dest, "global_step_5"))
    assert store.restore_checkpoint(dest, str(tmp_path / "d")) is None                                    # nothing complete: the run starts from the base model
    assert "holds no complete checkpoint" in capsys.readouterr().out and not os.path.exists(tmp_path / "d" / "latest_checkpointed_iteration.txt")


def test_a_destination_of_the_earlier_version_is_restored_only_when_its_file_count_is_right(tmp_path):
    """No manifest (written before 2026-11-29): the folder ``LATEST`` names is accepted on the file count ``LATEST`` states,
    and the state of the review's demonstration (1 file of 4) is refused."""
    dest = str(tmp_path / "dest")
    src = _checkpoint(str(tmp_path / "run" / "global_step_5"), 5)
    shutil.copytree(src, os.path.join(dest, "global_step_5"))
    store.Store(dest).put_text("LATEST", json.dumps(dict(global_step=5, folder="global_step_5", files=4)))
    assert store.restore_checkpoint(dest, str(tmp_path / "ok")) == 5
    for name in ("actor/adapter_model.safetensors", "actor/optim.pt", "data.pt"):
        os.remove(os.path.join(dest, "global_step_5", name))
    assert "holds 1 file(s) where LATEST counted 4" in store.incomplete(store.Store(dest), "global_step_5", 4)
    assert store.restore_checkpoint(dest, str(tmp_path / "bad")) is None


class _Bucket:
    """The four calls of boto3's S3 client that ``store.Store`` makes, on a dictionary."""

    def __init__(self):
        self.objects, self.order = {}, []

    def upload_file(self, local, bucket, key):
        with open(local, "rb") as f:
            self.objects[key] = f.read()
        self.order.append(key)

    def put_object(self, Bucket, Key, Body):
        self.objects[Key] = Body
        self.order.append(Key)

    def download_file(self, bucket, key, local):
        if key not in self.objects:
            raise RuntimeError("An error occurred (404) when calling the HeadObject operation: Not Found")
        with open(local, "wb") as f:
            f.write(self.objects[key])

    def get_object(self, Bucket, Key):
        import io
        if Key not in self.objects:
            raise RuntimeError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[Key])}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=None, ContinuationToken=None):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + 3]                                     # small pages: the continuation is walked
        out = {"Contents": [{"Key": k, "Size": len(self.objects[k])} for k in page]}
        if start + 3 < len(keys):
            out["NextContinuationToken"] = str(start + 3)
        return out


_STORE = store.Store


def _s3(bucket, prefix):
    s = _STORE.__new__(_STORE)
    s.uri, s.s3, s.bucket, s.prefix, s.client = f"s3://b/{prefix}", True, "b", prefix, bucket
    return s


def test_the_same_order_and_the_same_check_hold_on_an_object_store(tmp_path, monkeypatch):
    """The ``s3://`` branch with a stand-in for the client (no bucket here): markers last, sizes from the listing, restore
    with a fallback."""
    bucket = _Bucket()
    monkeypatch.setattr(store, "Store", lambda uri: _s3(bucket, uri[len("s3://b/"):]) if uri.startswith("s3://") else _STORE(uri))
    for step in (5, 10):
        assert store.publish_checkpoint(_checkpoint(str(tmp_path / "run" / f"global_step_{step}"), step), "s3://b/run/ckpt", step)["published"]
    assert bucket.order[-2:] == ["run/ckpt/global_step_10/MANIFEST.json", "run/ckpt/LATEST"] and len(bucket.order) == 12
    sizes = _s3(bucket, "run/ckpt").sizes("global_step_10")
    assert sizes == {"MANIFEST.json": len(bucket.objects["run/ckpt/global_step_10/MANIFEST.json"]), "actor/adapter_model.safetensors": 4000,
                     "actor/optim.pt": 3000, "curriculum_state.json": 200, "data.pt": 10}
    assert store.restore_checkpoint("s3://b/run/ckpt", str(tmp_path / "a")) == 10
    del bucket.objects["run/ckpt/global_step_10/actor/optim.pt"]
    assert store.restore_checkpoint("s3://b/run/ckpt", str(tmp_path / "b")) == 5
    assert open(tmp_path / "b" / "global_step_5" / "actor" / "optim.pt", "rb").read() == bytes([5]) * 3000
    mirror = str(tmp_path / "mirror")                                    # the mirror of a folder to the bucket (what train.sh runs)
    for step in (5, 10):
        store.publish_checkpoint(str(tmp_path / "run" / f"global_step_{step}"), os.path.join(mirror, "ckpt"), step)
    other = _Bucket()
    store.up(_s3(other, "runs/r/remote"), mirror)
    assert other.order[-1] == "runs/r/remote/ckpt/LATEST" and sorted(other.order[-3:-1]) == sorted(k for k in other.order if k.endswith("MANIFEST.json"))
    assert json.loads(other.objects["runs/r/remote/ckpt/LATEST"])["global_step"] == 10


def test_a_checkpoint_whose_upload_failed_is_not_announced(tmp_path, monkeypatch, capsys):
    dest = str(tmp_path / "dest")
    store.publish_checkpoint(_checkpoint(str(tmp_path / "run" / "global_step_5"), 5), dest, 5)
    put = store.Store.put
    monkeypatch.setattr(store.Store, "put", lambda self, path, rel: (_ for _ in ()).throw(OSError("no space")) if rel.endswith("optim.pt") else put(self, path, rel))
    latest = store.publish_checkpoint(_checkpoint(str(tmp_path / "run" / "global_step_10"), 10), dest, 10)
    assert latest["published"] is False and store.latest_checkpoint(dest)["global_step"] == 5           # LATEST was not moved
    assert not os.path.exists(os.path.join(dest, "global_step_10", "MANIFEST.json")) and "LATEST was not moved" in capsys.readouterr().out
    monkeypatch.undo()
    local = str(tmp_path / "mirror")                                     # and the mirror loop: a pass with a failed upload uploads no marker
    shutil.copytree(dest, local)
    store.publish_checkpoint(str(tmp_path / "run" / "global_step_10"), local, 10)
    monkeypatch.setattr(store.Store, "put", lambda self, path, rel: (_ for _ in ()).throw(OSError("no space")) if rel.endswith("data.pt") else put(self, path, rel))
    bucket, seen = str(tmp_path / "bucket"), {}
    store.up(store.Store(bucket), local, "", seen)
    assert not os.path.exists(os.path.join(bucket, "LATEST")) and "wait for the next pass" in capsys.readouterr().out
    monkeypatch.undo()
    store.up(store.Store(bucket), local, "", seen)                                                         # the next pass
    assert store.latest_checkpoint(bucket)["global_step"] == 10 and store.incomplete(store.Store(bucket), "global_step_10") is None


# ---------------------------------------------------------------------------------------------- 8. work disk and token budget
def _boot(script, **env):
    base = dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"), RUN_ID="x", OUT_URI="/nonexistent/out", REPO_SRC=ROOT, HOLD_S="0")
    return subprocess.run(["bash", os.path.join(NODE, script)], env=dict(base, **env), capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("script", ["train.sh", "train_smoke.sh", "calibrate.sh"])
def test_an_entry_script_refuses_to_start_without_a_named_work_disk_and_says_what_it_found(script):
    """``WORK_ROOT`` unset used to pick the largest writable mount, which is a network file system on some hosts."""
    r = _boot(script, MRGYM_STUB="1")
    assert r.returncode == 2 and "FATAL: WORK_ROOT is not set" in r.stdout and "This host has:" in r.stdout
    listed = [line for line in r.stdout.splitlines() if "GB free" in line]
    assert all(line.startswith("[boot]     /") for line in listed)                         # mount point, type, free space (where df has -T)
    text = open(os.path.join(NODE, script)).read()
    assert "pick_root" not in text and "${HOME:-/root}" not in text
    assert "nfs*|cifs*|smb*|fuse*|lustre*|gpfs*|ceph*|beegfs*|glusterfs*|9p*|afs*)" in text and "not on a local disk of this node" in text


def test_a_work_disk_on_a_network_mount_is_refused(tmp_path):
    """With a ``df`` that reports the folder on a FUSE mount (as a shared log folder can be on a cluster)."""
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "df").write_text("#!/bin/bash\necho 'Filesystem Type 1024-blocks Used Available Capacity Mounted on'\n"
                             "echo 'netfs:/export/logs fuse 50445903104 801765888 49644044288 2% /netlogs'\n")
    os.chmod(fake / "df", 0o755)
    env = dict(PATH=f"{fake}:{os.environ['PATH']}", WORK_ROOT=str(tmp_path / "work"))
    r = _boot("train.sh", **env)
    assert r.returncode == 2 and "is on a network or FUSE file system (fuse), not on a local disk" in r.stdout and "/netlogs" in r.stdout
    assert "network or FUSE: not a work disk" in r.stdout
    r = _boot("train.sh", MRGYM_STUB="1", **env)                         # a simulation may run there, with a warning
    assert "WARNING: WORK_ROOT=" in r.stdout and "accepted for a simulation only" in r.stdout and "FATAL: WORK_ROOT" not in r.stdout


def test_token_budget_reproduces_the_old_runs_and_states_the_b200_value_as_computed():
    h100, h200, b200 = (budget.CARD_MIB[c] for c in ("H100", "H200", "B200"))
    assert (h100, h200) == (81559, 143771) and b200 == int(180e9 / 2 ** 20)           # printed by the nodes of the old runs; 180 GB nominal
    old = budget.tokens_per_gpu(8192, 24576, h100)                                    # run v07
    assert old["tokens"] == 34816 == 8192 + 24576 + 2048 and old["ok"] and "shown to fit by run v07" in old["notes"][-1]
    recipe = budget.tokens_per_gpu(8192, 49152, h200, asked=59392)                    # runs v09 to v19: the literal of the recipe
    assert recipe["tokens"] == 59392 and recipe["ok"] and "shown to fit by runs v09 to v19" in recipe["notes"][-1]
    new = budget.tokens_per_gpu(8192, 49152, b200)
    assert new["tokens"] == 59392 and new["ok"] and new["fits"] == 83341 and "COMPUTED, NOT MEASURED" in new["notes"][-1]
    for value in (f"{old['fits']:,}", f"{recipe['fits']:,}", f"{new['fits']:,}", "34,816", "59,392", "COMPUTED, NOT MEASURED"):
        assert value in budget.__doc__, value                              # the table of the module text is this function
    # the review's case: MAX_RESPONSE_LEN lowered for 80 GB cards, the literal of the recipe kept
    kept = budget.tokens_per_gpu(8192, 24576, h100, asked=59392)
    assert kept["tokens"] == 34816 and kept["ok"] and "is more than one longest episode" in kept["notes"][0]
    assert budget.tokens_per_gpu(8192, 24576, h100, asked=20000)["tokens"] == 20000   # a smaller value is the launcher's own decision
    long = budget.tokens_per_gpu(8192, 49152, h100)                                   # the recipe's length on 80 GB cards
    assert not long["ok"] and long["fits"] == 35919 < 59392 and "lower MAX_RESPONSE_LEN to at most 24576" in long["notes"][-1]
    assert budget.tokens_per_gpu(8192, 49152)["ok"] and "not known" in budget.tokens_per_gpu(8192, 49152)["notes"][-1]
    printed = "0, NVIDIA H100 80GB HBM3, 81559 MiB, 580.178.04\n1, NVIDIA H100 80GB HBM3, 81559 MiB, 580.178.04\n"
    assert budget.gpu_memory(printed) == [81559, 81559] and budget.gpu_memory("no gpu") == []


def test_token_budget_command_and_the_scripts_that_call_it(tmp_path, capsys):
    gpus = tmp_path / "gpus.txt"
    gpus.write_text("".join(f"{i}, NVIDIA H200, 143771 MiB, 580.178.04\n" for i in range(8)))
    assert budget.main(["--prompt", "8192", "--response", "24576", "--gpus", str(gpus), "--asked", "59392"]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "34816" and "[budget] TOKENS_PER_GPU=59392 of the settings is more than one longest episode" in out.err
    assert budget.main(["--prompt", "8192", "--response", "49152", "--gpu-mib", "81559"]) == 2 and capsys.readouterr().out.strip() == "59392"
    lib = open(os.path.join(NODE, "lib.sh")).read()
    assert "token_budget()" in lib and "export TOKENS_PER_GPU=$n" in lib and "BUDGET_UNMEASURED_OK" in lib
    assert "\ntoken_budget\n" in open(os.path.join(NODE, "train.sh")).read() and "BUDGET_UNMEASURED_OK=1 token_budget" in open(os.path.join(NODE, "train_smoke.sh")).read()


def test_the_job_derives_the_budget_warns_of_a_practice_cell_and_stops_when_the_episode_does_not_fit(tmp_path):
    """The entry script in the simulation, to its first stage: the recipe's 49,152-token responses with the literal 59,392 on
    a node whose cards report the memory of an H100 (``GPU_MIB``, for a rehearsal without GPUs)."""
    env = dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"), MRGYM_STUB="1", STUB_SKIP_VENV="1", STUB_PYTHON=sys.executable, RUN_ID="b1",
               OUT_URI=str(tmp_path / "out"), REPO_SRC=ROOT, WORK_ROOT=str(tmp_path / "work"), HOLD_S="0", HEARTBEAT_S="0", MODEL_HF="stand-in/none",
               TRAIN_ARMS="Scanner/NoWrap-v1:1,2", MAX_PROMPT_LEN="8192", MAX_RESPONSE_LEN="49152", TOKENS_PER_GPU="59392", GPU_MIB="81559", OMP_NUM_THREADS="1")
    r = subprocess.run(["bash", os.path.join(NODE, "train.sh")], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 1, r.stdout[-2000:]
    assert "WARNING: Scanner/NoWrap-v1 level 1 is a practice level" in r.stdout
    assert "[budget] a card that reports 81559 MiB (H100) is estimated to hold 35919 tokens per micro-batch" in r.stdout
    assert "FAILED token budget: one longest episode (59392 tokens) is not estimated to fit the GPUs of this node" in r.stdout
    status = open(tmp_path / "out" / "runs" / "b1" / "progress.status").read()
    assert "WARNING practice level among the training cells" in status and "FAILED token budget" in status
    assert os.path.exists(tmp_path / "out" / "runs" / "b1" / "FAILED.txt") and "=== TRAIN 3 training" not in r.stdout     # nothing was trained


# ---------------------------------------------------------------------------------------------- 9. the readout: roles, claim levels, power
ARMS_V17 = [(NOWRAP, 1), (NOWRAP, 2)]


@pytest.fixture(scope="module")
def v17():
    return readout.readout(_rows("test_base_v17.jsonl.gz"), _rows("test_trained_v17.jsonl.gz"), [NULL], min_envs=1, train_arms=ARMS_V17, cut_max=0.50)


def test_readout_names_the_role_and_the_kind_of_every_cell(v17):
    cells = {(c["env_id"], c["level"]): c for c in v17["cells"]}
    assert {k: (c["role"], c["level_kind"]) for k, c in cells.items()} == {
        (NOWRAP, 1): ("trained", "practice"), (NOWRAP, 2): ("trained", "claim"),
        (NOWRAP, 3): ("untrained level of a trained family", "claim"), (NULL, 0): ("untrained family", "practice")}
    gains = {k: round(100 * c["paired"]["diff"], 1) for k, c in cells.items()}
    assert gains == {(NOWRAP, 1): 33.3, (NOWRAP, 2): 16.7, (NOWRAP, 3): 4.2, (NULL, 0): 43.8}            # the table of docs/training.md
    text = readout.text_table(v17)
    for line in ("Scanner/NoWrap-v1 L1 (trained; practice)", "Scanner/NoWrap-v1 L2 (trained; claim)",
                 "Scanner/NoWrap-v1 L3 (untrained level of a trained family; claim)", "Scanner/NullTissue-v0 L0 (untrained family; practice)"):
        assert line in text, line


def test_the_verdict_is_computed_on_claim_levels_and_the_pooled_number_is_kept_beside_it(v17):
    """Before: one row per environment pooled every level that was read out. NoWrap "trained +18.1 on 144 instances" held
    the never-trained level 3 and the practice level 1; the trained claim level alone is +16.7 on 48 instances."""
    pooled = {e["env_id"]: e for e in v17["environments"]}
    assert round(100 * pooled[NOWRAP]["paired"]["diff"], 1) == 18.1 and pooled[NOWRAP]["paired"]["instances"] == 144 and pooled[NOWRAP]["meets_rule"]
    assert v17["verdict"]["it_trained"] is True and v17["verdict"]["trained_environments_meeting_rule"] == 1      # as the stored report says
    claim = v17["claim_verdict"]
    h1 = claim["trained"][0]
    assert h1["env_id"] == NOWRAP and h1["levels"] == [2] and h1["practice_levels_left_out"] == [1]
    assert round(100 * h1["paired"]["diff"], 1) == 16.7 and round(100 * h1["paired"]["lo"], 1) == 7.0 and h1["paired"]["instances"] == 48 and h1["meets_rule"]
    h3 = claim["untrained"][0]
    assert h3["env_id"] == NULL and h3["levels"] == [] and h3["practice_levels_left_out"] == [0] and h3["meets_rule"] is None
    assert claim["no_harm_on_untrained"] is None and claim["it_trained"] is False
    assert any("H3 is not assessed" in n for n in claim["notes"]) and any("exploratory rule: 1 environment(s) needed here" in n for n in claim["notes"])
    text = readout.text_table(v17)
    assert "the pre-registered verdict (claim levels only" in text and "verdict on claim levels: 1 trained environment(s) meet the rule (needed 1)" in text
    assert "as computed before 2026-11-29 (pooled over every level read out, trained or not, practice or not" in text
    assert "pooled verdict: 1 trained environment(s) meet the rule (needed 1); no harm on the untrained environment: True; it trained: True" in text
    assert readout.one_line(v17).startswith("readout on claim levels: 1 trained environment(s) meet the rule (needed 1)")


def test_an_arm_that_gained_on_one_trained_level_is_not_diluted_by_the_levels_that_were_only_read():
    """The learnability memo's example: +20 points on the trained level, 0 on two levels that were only read out."""
    def rows(passes_by_level):
        return [dict(phase="test", step=0, attempt="a", env_id="A", level=lv, split="test-iid", seed=s, passed=bool(s < n), cut_replies=0)
                for lv, n in passes_by_level.items() for s in range(40)] + \
               [dict(phase="test", step=0, attempt="a", env_id="U", level=1, split="test-iid", seed=s, passed=bool(s < 10), cut_replies=0) for s in range(40)]
    base, trained = rows({1: 10, 2: 4, 3: 4}), rows({1: 18, 2: 4, 3: 4})
    r = readout.readout(base, trained, ["U"], min_envs=1, train_arms=[("A", 1)])
    assert round(100 * r["environments"][0]["paired"]["diff"], 1) == 6.7 and not r["environments"][0]["meets_rule"]    # pooled: "fails"
    h1 = r["claim_verdict"]["trained"][0]
    assert round(100 * h1["paired"]["diff"], 1) == 20.0 and h1["levels"] == [1] and h1["meets_rule"] and r["claim_verdict"]["it_trained"]
    assert {c["level"]: c["role"] for c in r["cells"] if c["env_id"] == "A"} == {1: "trained", 2: "untrained level of a trained family",
                                                                                3: "untrained level of a trained family"}
    assert all(c["level_kind"] == "unknown" for c in r["cells"]) and any("unknown to this package version" in n for n in r["claim_verdict"]["notes"])


def test_every_comparison_states_what_it_can_detect(v17):
    from mrgym.stats import power
    for c in v17["cells"]:
        d = c["detectable"]
        assert d["instances"] == 48 and d["episodes_per_instance"] == 2 and d["planned"] == pytest.approx(power.mde_paired(48, 2))
        assert d["measured"] == pytest.approx(2.8016 * c["paired"]["se"], rel=1e-3)
    assert round(100 * v17["cells"][0]["detectable"]["planned"], 1) == 20.9                              # 48 x 2: the learnability memo's number
    assert "detects 20.9 points (planned: 48 x 2, 80 % power)" in readout.text_table(v17)
    harm = [c for c in v17["cells"] if c["env_id"] == NULL][0]
    assert 100 * harm["detectable"]["measured"] > 3 * 5                   # a harm of 5 points is far below what one cell of 48 x 2 detects


def test_the_readout_without_trained_cells_is_the_old_one_and_says_so():
    base, trained = _rows("test_base_v17.jsonl.gz"), _rows("test_trained_v17.jsonl.gz")
    r = readout.readout(base, trained, [NULL], min_envs=1)
    assert r["claim_verdict"] is None and r["train_arms"] is None and r["verdict"]["it_trained"] is True
    assert "not given: the trained cells were not named (--train-arms)" in readout.text_table(r)
    assert readout.one_line(r).startswith("readout (pooled rows only")


# ---------------------------------------------------------------------------------------------- 10. practice levels among the arms
def test_a_training_arm_on_a_practice_level_is_named_aloud():
    warn = instances.practice_arms(instances.parse_arms("Scanner/NoWrap-v1:1,2"))
    assert len(warn) == 1 and warn[0].startswith("Scanner/NoWrap-v1 level 1 is a practice level") and "claim levels: 2, 3" in warn[0]
    assert instances.practice_arms(instances.parse_arms("Scanner/NoWrap-v1:2,3 Scanner/T1Vial-v0:2")) == []
    for env_id in mrgym.list_envs():                                     # every practice level of the registry is caught, no claim level is
        spec = mrgym.spec(env_id)
        if spec.family:
            claim = mrgym.gate.claim_levels(spec)
            got = instances.practice_arms([(env_id, lv) for lv in spec.levels])
            assert len(got) == len([lv for lv in spec.levels if lv not in claim]), env_id
    r = subprocess.run([sys.executable, "-m", "mrgym_verl.instances", "--practice", "Scanner/NoWrap-v1:1,2"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, "src"), ADAPTER])), timeout=120)
    assert r.returncode == 0 and r.stdout.startswith("Scanner/NoWrap-v1 level 1 is a practice level")
    assert "practice_warning \"$TRAIN_ARMS\"" in open(os.path.join(NODE, "train.sh")).read() and "WARNING: $line" in open(os.path.join(NODE, "lib.sh")).read()


def test_the_old_recipe_is_kept_with_a_note_at_its_top():
    text = open(os.path.join(ADAPTER, "qwen3.8-27b-nowrap.env")).read()
    assert text.startswith("# NOTE (2026-11-29). This file documents what was run") and "a practice level" in text.split("# Recipe:")[0]
    env = dict(line.split("#")[0].strip().split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#"))
    assert env["TRAIN_ARMS"] == '"Scanner/NoWrap-v1:1,2"' and env["TOKENS_PER_GPU"] == "59392" and "WORK_ROOT" not in env       # the settings as they were


# ---------------------------------------------------------------------------------------------- 11. one read, committed to
SECRET = "ab" * 32
CELLS = [(NULL, 1), (NULL, 2)]


def test_the_commitment_binds_the_held_out_instances_and_holds_neither_key_nor_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    ok, message = commit.begin(folder, "run1", CELLS, range(6), "test_base")
    assert ok and "over 12 instance(s) of test-iid" in message and "start 1" in message
    c = json.load(open(os.path.join(folder, "commitment.json")))
    assert c["run_id"] == "run1" and c["instances"] == 12 and c["cells"] == [[NULL, 1], [NULL, 2]] and c["seeds"] == list(range(6)) and len(c["root"]) == 64
    worlds = [mrgym.env.derive_seed(NULL, lv, "test-iid", s) for lv in (1, 2) for s in range(6)]
    written = "".join(open(os.path.join(folder, f)).read() for f in os.listdir(folder))
    assert SECRET not in written and not [w for w in worlds if w in written or w[:12] in written]
    # the same key, cells and seeds give the same root; anything else gives another
    assert commit.build("run1", CELLS, range(6))[0]["root"] == c["root"]
    monkeypatch.setenv("MRGYM_SECRET", "cd" * 32)
    assert commit.build("run1", CELLS, range(6))[0]["root"] != c["root"]
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    assert commit.build("run1", CELLS, range(7))[0]["root"] != c["root"] and commit.build("run1", CELLS[:1], range(6))[0]["root"] != c["root"]
    # it opens: the holder of the secret reveals, anybody verifies (mrgym epoch)
    from mrgym import epoch
    file = json.load(open(os.path.join(folder, "Scanner-NullTissue-v0.commit.json")))
    reveal = epoch.reveal(file)
    assert epoch.verify(file, reveal)["ok"] and reveal["levels"]["1"]["world_seeds"] == worlds[:6]
    monkeypatch.delenv("MRGYM_SECRET")
    with pytest.raises(mrgym.Error):
        commit.build("run1", CELLS, range(6))                             # no commitment without the secret


def test_a_second_read_of_the_same_run_id_is_refused_unless_forced_and_is_logged(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    args = ["--dir", folder, "--run-id", "run1", "--arms", f"{NULL}:1,2", "--seeds", "0-5"]
    assert commit.main(["begin", *args, "--part", "test_base"]) == 0
    assert commit.main(["begin", *args, "--part", "test_base"]) == 0     # started, never finished (a preemption): the same read again
    assert "start 2 (the earlier start was interrupted)" in capsys.readouterr().out
    assert commit.main(["done", "--dir", folder, "--part", "test_base"]) == 0
    assert commit.main(["begin", *args, "--part", "test_trained"]) == 0 and commit.main(["done", "--dir", folder, "--part", "test_trained"]) == 0
    capsys.readouterr()
    assert commit.main(["begin", *args, "--part", "test_trained"]) == 3  # finished once: a second read
    assert "REFUSED: test_trained was already read under run id run1" in capsys.readouterr().out
    assert commit.main(["begin", "--dir", folder, "--run-id", "run1", "--arms", f"{NULL}:1,2", "--seeds", "0-7", "--part", "test_more"]) == 3
    assert "committed to other instances" in capsys.readouterr().out     # the same run id, another list
    monkeypatch.setenv("MRGYM_SECRET", "cd" * 32)
    assert commit.main(["begin", *args, "--part", "test_other_key"]) == 3 and "committed to other instances" in capsys.readouterr().out
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    assert commit.main(["begin", *args, "--part", "test_trained", "--force"]) == 0
    assert "FORCED: test_trained was already read" in capsys.readouterr().out
    reads = [json.loads(line) for line in open(os.path.join(folder, "reads.jsonl"))]
    assert [(r["part"], r["event"]) for r in reads] == [("test_base", "start"), ("test_base", "start"), ("test_base", "done"), ("test_trained", "start"),
                                                        ("test_trained", "done"), ("test_trained", "refused"), ("test_more", "refused"),
                                                        ("test_other_key", "refused"), ("test_trained", "start")]
    assert reads[-1]["forced"] is True and "second read" in reads[-1]["reason"] and reads[1]["after_interrupted_starts"] == 1
    s = commit.summary(folder)
    assert s["starts"] == {"test_base": 2, "test_trained": 2} and len(s["forced"]) == 1 and s["refused"] == 3
    text = open(os.path.join(NODE, "train.sh")).read()
    assert "mrgym_verl.commit begin" in text and "${FORCE_SECOND_READ:+--force}" in text and '--commitment "$COMMIT/commitment.json"' in text
    assert text.index("mrgym_verl.commit begin") < text.index('launch_trainer "$W/out/$1.log" VAL_ONLY=1')            # before the split is opened
    assert text.index("mrgym_verl.commit write") < text.index('stage "3 training')                                    # and the list before the first step


def test_the_commitment_is_written_before_training_and_checked_at_every_start(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    args = ["--dir", folder, "--run-id", "run1", "--arms", f"{NULL}:1,2", "--seeds", "0-5"]
    assert commit.main(["write", *args]) == 0 and "written, before the first training step" in capsys.readouterr().out
    root = json.load(open(os.path.join(folder, "commitment.json")))["root"]
    assert commit.main(["write", *args]) == 0 and "holds for these instances" in capsys.readouterr().out          # a restart: the same list
    assert not os.path.exists(os.path.join(folder, "reads.jsonl"))                                                # nothing was read
    assert commit.main(["begin", *args, "--part", "test_base"]) == 0 and json.load(open(os.path.join(folder, "commitment.json")))["root"] == root
    monkeypatch.setenv("MRGYM_SECRET", "cd" * 32)
    assert commit.main(["write", *args]) == 3 and "REFUSED: run id run1 committed to other instances" in capsys.readouterr().out
    assert commit.main(["write", *args, "--force"]) == 0 and "FORCED" in capsys.readouterr().out
    assert json.load(open(os.path.join(folder, "commitment.json")))["root"] == root                              # the first commitment stays


def test_the_readout_carries_the_commitment(tmp_path, monkeypatch):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder = str(tmp_path / "commitment")
    commit.begin(folder, "run1", CELLS, range(6), "test_base")
    rows = [dict(phase="test", step=0, attempt="a", env_id=NULL, level=lv, split="test-iid", seed=s, passed=bool(s % 2), cut_replies=0)
            for lv in (1, 2) for s in range(6)]
    for name in ("base", "trained"):
        with open(tmp_path / f"{name}.jsonl", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    out = str(tmp_path / "readout.json")
    assert readout.main(["--base", str(tmp_path / "base.jsonl"), "--trained", str(tmp_path / "trained.jsonl"), "--train-arms", f"{NULL}:1",
                         "--commitment", os.path.join(folder, "commitment.json"), "--out", out]) == 0
    r = json.load(open(out))
    assert r["schema"] == "mrgym-verl-readout/2" and r["commitment"]["root"] == json.load(open(os.path.join(folder, "commitment.json")))["root"]
    assert r["commitment"]["starts"] == {"test_base": 1} and SECRET not in open(out).read()


def test_stored_logs_are_read_compressed():
    assert len(stoprules.load(os.path.join(RESULTS, "test_base_v17.jsonl.gz"))) == 384
    with gzip.open(os.path.join(RESULTS, "test_base_v17.jsonl.gz"), "rt") as f:
        assert json.loads(f.readline())["phase"] == "test"


def test_a_trainer_that_dies_for_no_reason_of_the_recipe_leaves_no_failure_marker():
    """A run lost five steps before its end to a collective operation that timed out on one GPU; the script then blamed
    the share of cut episodes and wrote the marker that forbids a restart. A crash that the log does not attribute to
    the recipe (out of memory, parser, no reward) ends the job without a marker; episodes cut by length never do."""
    lib = open(os.path.join(ROOT, "integrations", "verl", "node", "lib.sh"), encoding="utf-8").read()
    train = open(os.path.join(ROOT, "integrations", "verl", "node", "train.sh"), encoding="utf-8").read()
    body = lib.split("crashed() {", 1)[1].split("\n}\n", 1)[0]
    assert "FAILED.txt" not in body and "exit 75" in body and "final_sync" in body and "upload_logs" in body
    assert 'crashed "training ended with exit code $RC before step $TOTAL_STEPS' in train
    assert 'grep -q "context overflow" "$W/out/verdict.txt"; then fail "training:' in train
    assert '[ "$RC" = 0 ] || crashed "readout $1: the evaluation ended with exit code $RC' in train
    assert 'fail "training ended with exit code' not in train and '|| fail "readout $1: the evaluation ended' not in train
