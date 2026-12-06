"""Which secret a readout was played with (``key_id`` of ``mrgym_verl.commit``).

What was there before: a commitment bound a run to its instances, and its roots differ between two secrets, but no
file said which secret it was. The episode lines carry no name of it either, so the readouts of one key file could be
read under the label of another. ``key_id`` is a name of the secret that may be published: the commitment carries it,
and so does ``run_config.json`` of the records of a secret split.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADAPTER = os.path.join(ROOT, "integrations", "verl")
if not os.path.isdir(ADAPTER):
    pytest.skip("the tests are not running from a checkout of the repository", allow_module_level=True)
sys.path.insert(0, ADAPTER)

from mrgym_verl import commit, episode  # noqa: E402

from mrgym import keys  # noqa: E402

NULL = "Scanner/NullTissue-v0"
CELLS = [(NULL, 1)]
SEEDS = range(4)


@pytest.fixture()
def key_files(tmp_path):
    """Two key files as the command line writes them (``mrgym epoch keygen``): 32 random bytes as hex, mode 0600."""
    paths = [str(tmp_path / name) for name in ("first.key", "second.key")]
    for path in paths:
        subprocess.run([sys.executable, "-m", "mrgym.cli", "epoch", "keygen", "--out", path], check=True, capture_output=True, timeout=120)
    return paths


def _hex(path):
    with open(path, encoding="ascii") as f:
        return f.read().strip()


def _json(*names):
    with open(os.path.join(*names), encoding="utf-8") as f:
        return json.load(f)


def test_two_key_files_give_two_ids_one_file_gives_one_and_the_id_is_not_the_key(key_files):
    first, second = ({"MRGYM_SECRET_FILE": path} for path in key_files)
    a, b = commit.key_id(first), commit.key_id(second)
    assert a != b and commit.key_id(first) == a and commit.key_id(second) == b       # two files, two names; one file, one name
    assert all(len(x) == 16 and set(x) <= set("0123456789abcdef") for x in (a, b))
    text = _hex(key_files[0])
    raw = bytes.fromhex(text)
    assert commit.key_id({"MRGYM_SECRET": text}) == a                                # the same secret, however it is handed over
    assert a == keys.sub(raw, "key-id").hex()[:16]                                   # the package's derivation, with a purpose of its own
    assert a not in text and text not in a                                           # no part of the key as it is written
    plain = [h(x).hexdigest() for h in (hashlib.sha256, hashlib.sha512, hashlib.sha1, hashlib.md5) for x in (raw, text.encode(), (text + "\n").encode())]
    assert not any(a in digest for digest in plain)                                  # not a hash of the key that anybody could repeat on a guess
    assert not any(a in keys.sub(raw, purpose).hex() for purpose in ("world", "label", "log", "commit"))     # nor a piece of a sub-key that is used
    assert commit.key_id({}) is None                                                 # no secret configured: no name


def test_the_commitment_names_the_key_and_one_written_without_the_name_is_still_the_run_s(tmp_path, key_files):
    first, second = ({"MRGYM_SECRET_FILE": path} for path in key_files)
    folder = str(tmp_path / "commitment")
    ok, message = commit.write(folder, "run1", CELLS, SEEDS, environ=first)
    c = _json(folder, "commitment.json")
    assert ok and c["key_id"] == commit.key_id(first) and message.endswith(f"written, before the first training step of this start; key id {c['key_id']}")
    for name in os.listdir(folder):                                                  # the key itself is in no file of the commitment
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            assert _hex(key_files[0]) not in f.read(), name
    assert commit.summary(folder)["key_id"] == c["key_id"]                           # what a readout copies
    assert not os.path.exists(os.path.join(folder, "reads.jsonl"))

    # a commitment of a run that began before the field existed: the same file without it
    old = {k: v for k, v in c.items() if k != "key_id"}

    def earlier():
        with open(os.path.join(folder, "commitment.json"), "w", encoding="utf-8") as f:
            json.dump(old, f, indent=1)

    earlier()
    ok, message = commit.write(folder, "run1", CELLS, SEEDS, environ=first)         # the next start of the run, with the same key
    assert ok and "holds for these instances" in message and message.endswith(f"key id {c['key_id']}")
    assert _json(folder, "commitment.json") == dict(old, key_id=c["key_id"])        # nothing else of it changed: the root, the time, the run id
    reads = [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))]
    assert [(r["event"], r["part"], r["key_id"]) for r in reads] == [("key_id_added", None, c["key_id"])]
    assert commit.write(folder, "run1", CELLS, SEEDS, environ=first)[0]
    assert len(open(os.path.join(folder, "reads.jsonl")).readlines()) == 1          # added once
    earlier()
    ok, message = commit.begin(folder, "run1", CELLS, SEEDS, "test_base", environ=first)       # a start of a readout part does the same
    assert ok and message.endswith("test_base: start 1") and _json(folder, "commitment.json")["key_id"] == c["key_id"]
    s = commit.summary(folder)
    assert s["reads"] == {"test_base": dict(reads=1, starts=1, continued=0, finished=0)} and s["refused"] == 0 and not s["forced"]

    # another key: other instances, refused as it always was; the name in the file stays, and none is added to a file without one
    ok, message = commit.write(folder, "run1", CELLS, SEEDS, environ=second)
    assert not ok and "committed to other instances" in message and _json(folder, "commitment.json")["key_id"] == c["key_id"]
    earlier()
    assert not commit.write(folder, "run1", CELLS, SEEDS, environ=second)[0] and "key_id" not in _json(folder, "commitment.json")
    other = str(tmp_path / "other")
    assert commit.write(other, "run2", CELLS, SEEDS, environ=second)[0]
    theirs = _json(other, "commitment.json")
    assert theirs["key_id"] == commit.key_id(second) != c["key_id"] and theirs["root"] != c["root"]      # two keys: two names, two roots


def test_the_records_of_a_secret_split_name_the_key_and_those_of_a_public_split_do_not(tmp_path, monkeypatch, key_files):
    monkeypatch.setenv("MRGYM_SECRET_FILE", key_files[0])
    monkeypatch.delenv("MRGYM_SECRET", raising=False)
    for run, split in (("readout", "test-iid"), ("training", "train"), ("dev", "dev")):
        folder = str(tmp_path / run / "episodes" / "one")
        os.makedirs(folder)
        episode._note_run(folder, "a command", "a model", split)
    entry = lambda run: _json(str(tmp_path), run, "run_config.json")["invocations"][0]         # noqa: E731
    assert entry("readout")["key_id"] == commit.key_id() == commit.key_id({"MRGYM_SECRET_FILE": key_files[0]})
    assert "key_id" not in entry("training") and "key_id" not in entry("dev")       # their worlds are made without the secret
    assert {k: v for k, v in entry("readout").items() if k not in ("key_id", "utc")} == {k: v for k, v in entry("training").items() if k != "utc"}
    folder = str(tmp_path / "unnamed" / "episodes" / "one")                          # a caller that names no split writes what was written before
    os.makedirs(folder)
    episode._note_run(folder, "a command", "a model")
    assert "key_id" not in entry("unnamed")
    for run in ("readout", "training", "dev", "unnamed"):
        with open(str(tmp_path / run / "run_config.json"), encoding="utf-8") as f:
            assert _hex(key_files[0]) not in f.read()
