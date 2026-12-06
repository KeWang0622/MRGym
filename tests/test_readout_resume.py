"""A readout part that is interrupted continues inside the part.

What failed before: a job that was preempted inside ``test_base`` or ``test_trained`` played the part again from its
first episode at the next start, and the readout kept the newest start only. One run lost four interrupted starts of
its base part that way. Now a start plays the episodes that no earlier start finished, the commitment log records it
as the same read continued, and the readout uses one finished episode per (instance, episode index).

Nothing here needs a GPU or verl. The last test runs the node script with its stand-ins (``MRGYM_STUB=1``): a job that
is killed inside a part and started again on an empty work disk, three times, and a job that is never interrupted. It
is five starts of a whole job and takes close to two minutes.
"""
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

from mrgym_verl import commit, instances, readout, resume, stoprules  # noqa: E402

RESULTS = os.path.join(ROOT, "docs", "experiments", "27b", "results")
NODE = os.path.join(ADAPTER, "node")
NULL, NOWRAP = "Scanner/NullTissue-v0", "Scanner/NoWrap-v1"
CELLS = [(NULL, 1), (NOWRAP, 2)]
SEEDS = range(5)
SECRET = "ab" * 32


def _line(key, attempt, passed=None, step=0):
    env_id, level, split, seed, index = key
    return dict(phase="test", step=step, attempt=attempt, env_id=env_id, level=level, split=split, seed=seed, session=index,
                passed=bool((seed + index + level) % 3 == 0) if passed is None else passed, cut_replies=0)


def _keys(val_n=2):
    return [key for _, key in resume.expected(CELLS, SEEDS, val_n)]


def _without(r, *names):
    return {k: v for k, v in r.items() if k not in names}


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------------------------------------- 1. which lines a readout uses
def test_a_part_that_was_played_once_is_read_as_before():
    """Every stored evaluation log: the lines are those the readout took until now, and its numbers are the same."""
    old = lambda rows: [r for r in stoprules._newest_attempt(rows) if r.get("phase") == "test"]       # noqa: E731  the loader until now
    names = sorted(n for n in os.listdir(RESULTS) if n.startswith("test_"))
    assert len(names) >= 10
    for name in names:
        rows = stoprules.load(os.path.join(RESULTS, name))
        kept, info = resume.select(rows)
        assert kept == old(rows), name
        assert info["rule"] == (resume.ONE if info["starts"] == 1 else resume.COMPLETE) and info["episodes_used"] == len(kept), name
    for run in ("v09", "v11", "v17"):
        base, trained = (stoprules.load(os.path.join(RESULTS, f"test_{part}_{run}.jsonl.gz")) for part in ("base", "trained"))
        new = readout.readout(base, trained, [NULL], min_envs=1, train_arms=[(NOWRAP, 1), (NOWRAP, 2)], cut_max=0.5)
        was = readout.readout(old(base), old(trained), [NULL], min_envs=1, train_arms=[(NOWRAP, 1), (NOWRAP, 2)], cut_max=0.5)
        assert json.dumps(_without(new, "parts")) == json.dumps(_without(was, "parts")), run     # the same bytes, apart from the added field
        assert "starts:" not in readout.text_table(new) or new["parts"]["base"]["starts"] > 1
    # the stored base part of v09 was started twice and played from its first episode the second time: its complete start is read
    v09 = resume.select(stoprules.load(os.path.join(RESULTS, "test_base_v09.jsonl.gz")))[1]
    assert v09["rule"] == resume.COMPLETE and [s["used"] for s in v09["by_start"]] == [0, v09["episodes_used"]] and v09["episodes_not_used"] > 0


def test_a_continued_part_is_the_union_of_its_starts_one_line_per_episode():
    keys = _keys()
    first, second = keys[::3], [k for i, k in enumerate(keys) if i % 3]                # an interrupted start leaves scattered episodes
    rows = [_line(k, "a") for k in first] + [_line(k, "b") for k in second]
    kept, info = resume.select(rows)
    assert sorted(resume.episode_keys(kept)) == sorted(keys) and len(kept) == len(keys) == 20
    assert info == dict(rule=resume.UNION, starts=2, episodes_used=20, episodes_not_used=0,
                        by_start=[dict(attempt="a", finished=7, used=7), dict(attempt="b", finished=13, used=13)])
    assert [r for r in stoprules._newest_attempt(rows) if r["phase"] == "test"] == rows[7:]              # until now: 7 finished episodes were dropped
    # the numbers are those of the same episodes played in one start: nothing counted twice, nothing dropped
    one = [dict(r, attempt="a") for r in rows]
    union, single = readout.readout(rows, one, [NULL], min_envs=1, train_arms=[(NOWRAP, 2)]), readout.readout(one, one, [NULL], min_envs=1, train_arms=[(NOWRAP, 2)])
    assert _without(union, "parts") == _without(single, "parts") and union["episodes"] == dict(base=20, trained=20)
    assert all(c["base"]["episodes"] == 10 and c["base"]["instances"] == 5 and c["paired"]["diff"] == 0.0 for c in union["cells"])
    text = readout.text_table(union)
    assert ("starts: the base part was started 2 times: 20 episode(s) are used (union of the starts; per start, in order: 7 of 7, 13 of 13), "
            "0 finished episode(s) are not used; the episodes kept from an interrupted start are those that ended first") in text
    assert "starts: the trained part" not in text and "starts:" not in readout.text_table(single)
    # an episode that two starts finished (logs written before a part continued): the line that was written first is the one used
    again = rows[:7] + [_line(k, "b", passed=True) for k in keys[:12]] + [_line(k, "c", passed=False) for k in keys[6:]]
    kept, info = resume.select(again)
    assert sorted(resume.episode_keys(kept)) == sorted(keys) and info["rule"] == resume.UNION and info["episodes_not_used"] == len(again) - 20
    by_key = dict(zip(resume.episode_keys(kept), kept))
    assert all(by_key[k]["attempt"] == ("a" if k in first else "b" if k in keys[:12] else "c") for k in keys)


def test_a_part_that_was_played_again_from_its_first_episode_is_read_by_its_complete_start():
    """What every interrupted part looked like until now, and what a forced second read looks like: the newest start that
    alone holds every episode is the one read, as before; a later start that was itself interrupted does not replace it."""
    keys = _keys()
    rows = [_line(k, "a", passed=True) for k in keys[:9]] + [_line(k, "b", passed=False) for k in keys]
    kept, info = resume.select(rows)
    assert kept == rows[9:] == [r for r in stoprules._newest_attempt(rows) if r["phase"] == "test"] and info["rule"] == resume.COMPLETE
    assert info["by_start"] == [dict(attempt="a", finished=9, used=0), dict(attempt="b", finished=20, used=20)]
    forced = rows + [_line(k, "c", passed=True) for k in keys]                         # a forced second read of the whole list replaces the first
    assert resume.select(forced)[0] == forced[29:]
    cut = rows + [_line(k, "c", passed=True) for k in keys[:4]]                        # ... and an interrupted one does not (it did: the newest start won)
    assert resume.select(cut)[0] == rows[9:] and len([r for r in stoprules._newest_attempt(cut) if r["phase"] == "test"]) == 4


def test_lines_of_other_phases_and_logs_without_an_episode_index():
    keys = _keys()
    dev = [dict(_line(k, "a"), phase="dev") for k in keys[:3]]
    rows = dev + [_line(k, "a") for k in keys]
    assert resume.select(rows)[0] == rows[3:] and resume.select(rows, "dev")[0] == dev
    # a log without ``session``: the lines of an instance are counted inside each start
    bare = [{k: v for k, v in _line(key, a).items() if k != "session"} for a, part in (("a", keys[:8]), ("b", keys[8:])) for key in part]
    assert resume.episode_keys(bare) == keys
    kept, info = resume.select(bare)
    assert len(kept) == 20 and info["rule"] == resume.UNION


# ---------------------------------------------------------------------------------------------- 2. what is left to play
def test_the_rows_of_a_continued_part_are_the_episodes_without_a_line(tmp_path, capsys):
    keys = _keys()
    done = keys[::3] + [keys[1]]
    log = str(tmp_path / "part" / "episodes.jsonl")
    args = ["--name", "test_base", "--episodes", log, "--arms", f"{NULL}:1 {NOWRAP}:2", "--seeds", "0-4", "--val-n", "2"]
    rest = str(tmp_path / "data" / "test_rest.jsonl")
    assert resume.main([*args, "--rows", rest]) == 0                                   # no log yet: the whole list, as before
    assert capsys.readouterr().out.splitlines() == ["test_base: 0 of 20 episode(s) finished in 0 start(s), 20 to play", "all"] and not os.path.exists(rest)
    _write(log, [_line(k, "a") for k in done] + [dict(_line(keys[0], "a"), phase="dev"), _line((NULL, 1, "test-iid", 99, 0), "a")])
    with open(log, "a") as f:
        f.write('{"phase": "test", "env_id": "Scanner/Null')                           # a line cut by the kill
    assert resume.main([*args, "--per-cell", "--rows", rest]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "test_base: 8 of 20 episode(s) finished in 1 start(s), 12 to play; 1 line(s) are of no episode of the list" and out[-1] == "rest"
    assert out[1].split() == [f"{NULL}/L1", "5", "of", "10", "finished,", "5", "to", "play"] and out[2].split()[:4] == [f"{NOWRAP}/L2", "3", "of", "10"]
    rows = instances.read_rows(rest)
    left = [(x["env_id"], x["level"], x["split"], x["seed"], x["episode"]) for x in (r["extra_info"] for r in rows)]
    assert left == [k for k in keys if k not in done] and len(set(left)) == 12         # every episode that is left, once, in the order of the list
    assert [r["extra_info"]["index"] for r in rows] == list(range(12)) and all(r["extra_info"]["phase"] == "test" for r in rows)
    whole = {(x["env_id"], x["level"], x["seed"]): r for r in instances.static_rows(CELLS, SEEDS, "test-iid", "test") for x in [r["extra_info"]]}
    for r in rows:                                                                     # a row of the list, plus the index of the episode
        x = r["extra_info"]
        source = whole[(x["env_id"], x["level"], x["seed"])]
        assert _without(r, "extra_info") == _without(source, "extra_info") and _without(x, "index", "episode") == _without(source["extra_info"], "index")
    assert open(log).read().endswith('"Scanner/Null\n')                               # the cut line got its end: the next line is not glued to it
    _write(log, [_line(k, "b") for k in left])
    assert resume.main([*args, "--rows", rest]) == 0 and capsys.readouterr().out.splitlines()[-1] == "none"
    s = resume.status(CELLS, SEEDS, 2, stoprules.load(log))
    assert (s["expected"], s["finished"], s["to_play"], s["starts"], s["missing"]) == (20, 20, 0, 2, [])
    # three episodes per instance: the two finished ones stay, the third of every instance is left
    more = resume.status(CELLS, SEEDS, 3, stoprules.load(log))
    assert (more["expected"], more["finished"], more["to_play"]) == (30, 20, 10) and {key[-1] for _, key in more["missing"]} == {2}


# ---------------------------------------------------------------------------------------------- 3. one read, continued
def test_the_commitment_log_shows_one_read_continued_and_still_refuses_a_second_read(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MRGYM_SECRET", SECRET)
    folder, log = str(tmp_path / "commitment"), str(tmp_path / "test_base" / "episodes.jsonl")
    keys = _keys()
    args = ["--dir", folder, "--run-id", "run1", "--arms", f"{NULL}:1 {NOWRAP}:2", "--seeds", "0-4"]
    begin = lambda *more: commit.main(["begin", *args, "--part", "test_base", "--episodes", log, "--val-n", "2", *more])       # noqa: E731
    assert begin() == 0 and capsys.readouterr().out.strip().endswith("test_base: start 1")
    _write(log, [_line(k, "a") for k in keys[:7]])                                     # interrupted after 7 episodes
    assert begin() == 0
    assert capsys.readouterr().out.strip().endswith("test_base: start 2 (the earlier start was interrupted): the read continues, 7 of 20 episode(s) "
                                                    "are finished, 13 to play")
    _write(log, [_line(k, "b") for k in keys[7:16]])                                   # interrupted again
    assert begin() == 0 and "the read continues, 16 of 20 episode(s) are finished, 4 to play" in capsys.readouterr().out
    _write(log, [_line(k, "c") for k in keys[16:]])
    assert commit.main(["done", "--dir", folder, "--part", "test_base"]) == 0
    reads = [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))]
    assert [(r["event"], r.get("read"), r.get("episodes_finished"), r.get("episodes_to_play")) for r in reads] == [
        ("start", "first", 0, 20), ("start", "continued", 7, 13), ("start", "continued", 16, 4), ("done", None, None, None)]
    assert all(r["episodes_expected"] == 20 and r["forced"] is False for r in reads[:3])
    s = commit.summary(folder)
    assert s["reads"] == {"test_base": dict(reads=1, starts=3, continued=2, finished=1)} and s["starts"] == {"test_base": 3} and not s["forced"]
    # the part is finished: another start of it would be a second read of the same instances, and is refused as before
    capsys.readouterr()
    assert begin() == 3 and "REFUSED: test_base was already read under run id run1" in capsys.readouterr().out
    assert commit.summary(folder)["refused"] == 1 and commit.summary(folder)["reads"]["test_base"]["starts"] == 3
    assert begin("--force") == 0 and "FORCED: test_base was already read" in capsys.readouterr().out
    forced = [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))][-1]
    assert (forced["forced"], forced["read"], forced["episodes_to_play"]) == (True, "again", 20)        # a forced start plays the whole list
    assert commit.summary(folder)["reads"]["test_base"] == dict(reads=2, starts=4, continued=2, finished=1)
    # without the episode log the line is the one it was (other callers of ``begin`` are not changed)
    assert commit.main(["begin", *args, "--part", "test_trained"]) == 0
    assert "read" not in [json.loads(x) for x in open(os.path.join(folder, "reads.jsonl"))][-1]


def test_the_node_script_lists_what_is_left_before_it_starts_a_part():
    text = open(os.path.join(NODE, "train.sh")).read()
    stage = text[text.index('stage "4 readout'):]
    assert 'for part in test_base test_trained; do log "$(part_status "$part"' in stage                 # one line per part at the start of the stage
    assert stage.index("mrgym_verl.resume --name") < stage.index("mrgym_verl.commit begin") < stage.index('launch_trainer "$W/out/$1.log" VAL_ONLY=1')
    assert 'rest) file=test_rest; n=1 ;;' in stage and 'VAL_FILE="$file" VAL_N="$n"' in stage          # a row per episode is played once
    assert '${eps:+--episodes "$eps" --val-n "$VAL_N"} ${FORCE_SECOND_READ:+--force}' in stage
    assert 'if [ -z "${FORCE_SECOND_READ:-}" ]; then' in stage                                           # a forced read plays the whole list
    loop = open(os.path.join(ADAPTER, "mrgym_verl", "agent_loop.py")).read()                            # the trainer's loop logs the row's episode index
    assert 'if info.get("episode") is not None:' in loop and 'session = int(info["episode"])' in loop
    assert '[ -n "${SIM_DIE_AT_STEP:-}${SIM_DIE_IN_PART:-}" ]' in open(os.path.join(NODE, "lib.sh")).read()


# ---------------------------------------------------------------------------------------------- 4. the job, killed inside a part
TRAINED, UNTRAINED = "Scanner/T1Vial-v0", "Scanner/TransmitAdjust-v0"
TEST_ARMS, TEST_SEEDS, VAL_N = f"{TRAINED}:2 {UNTRAINED}:2", "0-2", 2
EPISODES = 2 * 3 * VAL_N                                                               # cells x seeds x episodes per instance, in each part


class Job:
    """One run id of ``train.sh`` with the stand-ins. Every start gets an empty work disk: what a start knows of the earlier
    ones is what the mirror holds."""

    def __init__(self, tmp, run, key, **settings):
        self.tmp, self.run, self.starts, self.out = str(tmp), run, 0, os.path.join(str(tmp), "out", "runs", run)
        self.env = dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"), MRGYM_STUB="1", STUB_SKIP_VENV="1", STUB_PYTHON=sys.executable,
                        RUN_ID=run, OUT_URI=os.path.join(self.tmp, "out"), REPO_SRC=ROOT, HOLD_S="0", HEARTBEAT_S="0", SYNC_EVERY="1", WATCH_EVERY="5",
                        OMP_NUM_THREADS="1", MODEL_HF="stand-in/none", GPU_MIB="144000", TRAIN_ARMS=f"{TRAINED}:2", BASE_RATE="0.45", TEST_ARMS=TEST_ARMS,
                        UNTRAINED=UNTRAINED, TEST_SEEDS=TEST_SEEDS, SECRET_URI=key, TOTAL_STEPS="1", SAVE_FREQ="1", TEST_FREQ="1", PROMPTS_PER_STEP="1",
                        GROUP_SIZE="2", DEV_SEEDS="0-0", VAL_N=str(VAL_N), VAL_BEFORE_TRAIN="0", NO_REWARD_STEPS="9", HARNESS_STEPS="9", MIXED_MIN="0",
                        SUBMIT_MIN="0", COLLAPSE_STEPS="99", FUTILITY_FROM_STEP="99", MASTERED="1.01", MIN_ENVS="1", **settings)

    def start(self, die_in=None, after=0):
        self.starts += 1
        kill = dict(SIM_DIE_IN_PART=die_in, SIM_DIE_AFTER_EPISODES=str(after), SIM_DIE_WAIT_S="3") if die_in else {}
        p = subprocess.run(["bash", os.path.join(NODE, "train.sh")], env=dict(self.env, WORK_ROOT=os.path.join(self.tmp, f"node{self.starts}_{self.run}"), **kill),
                           capture_output=True, text=True, timeout=600)
        assert (p.returncode != 0 and "SIM_DIE_AT=trainer: killing the job" in p.stdout) if die_in else p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
        return p.stdout

    def lines(self, part):
        return [r for r in stoprules.load(os.path.join(self.out, "remote", part, "episodes.jsonl")) if r["phase"] == "test"]

    def by_start(self, part):
        counts: dict = {}
        for r in self.lines(part):
            counts[r["attempt"]] = counts.get(r["attempt"], 0) + 1
        return list(counts.values())

    def keys(self, part):
        return resume.episode_keys(self.lines(part))

    def reads(self):
        with open(os.path.join(self.out, "remote", "commitment", "reads.jsonl"), encoding="utf-8") as f:
            return [json.loads(x) for x in f]


@pytest.fixture(scope="module")
def key(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("key") / "secret.key")
    subprocess.run([sys.executable, "-m", "mrgym.cli", "epoch", "keygen", "--out", path], check=True, capture_output=True, timeout=120)
    return path


def _expected():
    return sorted(key for _, key in resume.expected(instances.parse_arms(TEST_ARMS), range(3), VAL_N))


def test_a_job_killed_three_times_inside_the_readout_plays_every_episode_once_and_reads_out_like_an_uninterrupted_job(tmp_path, key):
    """Before, the start after a kill played the part again from its first episode and the readout kept that start only.

    The stand-in draws from one random stream for all its episodes, so two jobs do not play the same episodes. Here the
    policy is fixed to the reference procedure (p = 1, no idle episode): the outcome of an episode is then a function of
    its instance, and the readout of the interrupted job must be the one of a job that was never interrupted."""
    fixed = dict(SIM_THETA0="20", SIM_IDLE_SHARE="0")
    job = Job(tmp_path, "k3", key, **fixed)
    job.start(die_in="test_base", after=4)
    first = len(job.lines("test_base"))                                                # what the mirror held when the job was killed
    assert 1 <= first <= 4 and not os.path.exists(os.path.join(job.out, "remote", "test_base", "EVAL_DONE"))
    out = job.start(die_in="test_base", after=3)                                       # a fresh node: the part continues, and is interrupted again
    assert f"test_base: {first} of {EPISODES} episode(s) finished in 1 start(s), {EPISODES - first} to play" in out     # the line at the start of stage 4
    assert f"test_trained: 0 of {EPISODES} episode(s) finished in 0 start(s), {EPISODES} to play" in out
    assert f"test_base: start 2 (the earlier start was interrupted): the read continues, {first} of {EPISODES} episode(s) are finished, {EPISODES - first} to play" in out
    second = len(job.lines("test_base")) - first
    assert 1 <= second <= 3 and len(set(job.keys("test_base"))) == first + second      # no episode of the first start was played again
    job.start(die_in="test_trained", after=5)                                          # the base part ends; killed in the trained part
    third = len(job.lines("test_trained"))
    assert job.by_start("test_base") == [first, second, EPISODES - first - second] and 1 <= third <= 5       # the third start played the missing episodes, and no other
    assert os.path.exists(os.path.join(job.out, "remote", "test_base", "EVAL_DONE")) and not os.path.exists(os.path.join(job.out, "readout.json"))
    out = job.start()
    assert f"test_base: {EPISODES} of {EPISODES} episode(s) finished in 3 start(s), 0 to play; evaluated" in out and "test_base: already evaluated" in out
    assert f"test_trained: {third} of {EPISODES} episode(s) finished in 1 start(s), {EPISODES - third} to play" in out
    for part in ("test_base", "test_trained"):                                         # exactly instances x VAL_N episodes in the union, each once
        assert sorted(job.keys(part)) == _expected() and len(job.lines(part)) == EPISODES, part
    assert job.by_start("test_trained") == [third, EPISODES - third] and os.path.exists(os.path.join(job.out, "DONE.txt"))
    reads = job.reads()
    assert [(r["part"], r["event"], r.get("read")) for r in reads] == [
        ("test_base", "start", "first"), ("test_base", "start", "continued"), ("test_base", "start", "continued"), ("test_base", "done", None),
        ("test_trained", "start", "first"), ("test_trained", "start", "continued"), ("test_trained", "done", None)]
    assert [r.get("episodes_to_play") for r in reads] == [EPISODES, EPISODES - first, EPISODES - first - second, None, EPISODES, EPISODES - third, None]
    mine = json.load(open(os.path.join(job.out, "readout.json")))
    assert mine["commitment"]["reads"] == dict(test_base=dict(reads=1, starts=3, continued=2, finished=1), test_trained=dict(reads=1, starts=2, continued=1, finished=1))
    assert mine["commitment"]["refused"] == 0 and not mine["commitment"]["forced"]
    assert mine["parts"]["base"]["rule"] == mine["parts"]["trained"]["rule"] == resume.UNION
    assert [x["used"] for x in mine["parts"]["base"]["by_start"]] == [first, second, EPISODES - first - second] and mine["parts"]["base"]["episodes_not_used"] == 0
    assert "starts: the base part was started 3 times" in open(os.path.join(job.out, "readout.txt")).read()

    whole = Job(tmp_path, "k0", key, **fixed)                                          # the same settings, never interrupted
    whole.start()
    assert whole.by_start("test_base") == whole.by_start("test_trained") == [EPISODES]
    theirs = json.load(open(os.path.join(whole.out, "readout.json")))
    assert theirs["parts"]["base"]["rule"] == theirs["parts"]["trained"]["rule"] == resume.ONE
    assert theirs["commitment"]["reads"] == dict(test_base=dict(reads=1, starts=1, continued=0, finished=1), test_trained=dict(reads=1, starts=1, continued=0, finished=1))
    played = lambda j, part: sorted((k, r["passed"], r["outcome"]) for k, r in zip(j.keys(part), j.lines(part)))       # noqa: E731
    for part in ("test_base", "test_trained"):                                         # episode by episode the same results
        assert played(job, part) == played(whole, part)

    def same(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return a == pytest.approx(b, rel=1e-9, abs=1e-12) if isinstance(a, float) and isinstance(b, float) else a == b

    assert same(_without(mine, "parts", "commitment"), _without(theirs, "parts", "commitment"))      # the readout of the uninterrupted job
    assert mine["episodes"] == dict(base=EPISODES, trained=EPISODES) and len(mine["cells"]) == 2
    assert all(c["paired"]["instances"] == 3 and c["base"]["episodes"] == c["trained"]["episodes"] == 6 for c in mine["cells"])
