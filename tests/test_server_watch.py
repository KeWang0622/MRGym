"""The watch of the model servers during the plan of a calibration job (``integrations/verl/node/lib.sh``:
``watch_servers``, ``drop_server``, ``settle_drops``; ``node/calibrate.sh``), without a GPU or a model server: the
server is the stand-in of the simulation, and its switch makes it a server whose engine stands still.

What is shown
  * the pure parts: the port of a process among the ports in use, the ports in use after a drop, the number of passes
  * the check: a stand-in that answers passes it and keeps its random draws; one that stands still fails it by the
    timeout while its other routes answer; a refusal fails it with the server's words
  * a drop: the mark, the note in ``run_config.json``, the server and the processes of its port ended with their
    children, the other processes and servers left alone
  * the job: with a server that stands still it drops the server, plays its episodes on the other one and ends done;
    with its only server standing still it fails and names the port; with servers that answer it says nothing new

What is NOT shown here (it needs a model server on GPUs): that an engine which stands still leaves the request
unanswered as the stand-in does, that a busy server answers the check within the timeout, and that killing the
process tree of a server frees its GPUs.
"""
import glob
import json
import os
import subprocess
import sys
import urllib.request

import mrgym
from mrgym import calibrate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERL = os.path.join(ROOT, "integrations", "verl")
NODE = os.path.join(VERL, "node")
PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(mrgym.__file__)))     # where a child process finds the package
sys.path.insert(0, VERL)

from mrgym_verl import dropped, mixstub  # noqa: E402

NOWRAP = "Scanner/NoWrap-v1"
MODEL = "mix:0.5:0.0"


def _lib(tmp_path, script: str, timeout: int = 60, **env):
    """``script`` in a shell that has sourced lib.sh as an entry script does after its bootstrap."""
    head = (f'RUN_ID=x OUT_URI={tmp_path}/out REPO={ROOT} W={tmp_path}/w STUB=1 HOLD_S=0 BOOT_PY={sys.executable} PYBIN={sys.executable} '
            f'CAL={tmp_path}/cal; mkdir -p "$W/out" "$W/run"; source {NODE}/lib.sh; ')
    return subprocess.run(["bash", "-c", head + script], capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, PYTHONPATH=os.pathsep.join([PACKAGE, VERL]), **env))


# ------------------------------------------------------------------ the pure parts
def test_a_process_plays_on_a_port_in_use_and_a_dropped_port_is_not_one(tmp_path):
    ports = 'for p in 0 1 2 3 4 5; do port_of $p; done | paste -sd" " -'
    state = f'settle_drops; echo "${{PORTS[*]}}|${{DROPPED[*]}}|$({ports})"'
    r = _lib(tmp_path, f'PORTS=(8000 8001 8002); : > "$W/out/dropped.txt"; {state}; '
                       f'echo "8001 2026-01-31T10:00:00Z" >> "$W/out/dropped.txt"; {state}; {state}; '
                       f'echo "8000 2026-01-31T10:05:00Z" >> "$W/out/dropped.txt"; {state}; '
                       f'echo "8002 2026-01-31T10:09:00Z" >> "$W/out/dropped.txt"; settle_drops; echo "${{#PORTS[@]}} port(s), ${{#DROPPED[@]}} dropped"')
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "8000 8001 8002||8000 8001 8002 8000 8001 8002",                                    # no drop: process p on port p mod 3, as before
        "8000 8002|8001 (2026-01-31T10:00:00Z)|8000 8002 8000 8002 8000 8002",              # the shares stay, the ports are those in use
        "8000 8002|8001 (2026-01-31T10:00:00Z)|8000 8002 8000 8002 8000 8002",              # read again after the next pass: the same
        "8002|8001 (2026-01-31T10:00:00Z) 8000 (2026-01-31T10:05:00Z)|8002 8002 8002 8002 8002 8002",
        "0 port(s), 3 dropped"]


def test_three_passes_and_one_more_for_every_dropped_server_and_none_without_a_server(tmp_path):
    passes = 'for pass in 1 2 3 4 5 6; do plan_goes_on $pass && echo -n y || echo -n n; done; echo'
    r = _lib(tmp_path, f'PORTS=(8000 8001 8002); {passes}; DROPPED=("8001 (t)"); PORTS=(8000 8002); {passes}; '
                       f'DROPPED=("8001 (t)" "8000 (t)"); PORTS=(8002); {passes}; DROPPED=("8001 (t)" "8000 (t)" "8002 (t)"); PORTS=(); {passes}')
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["yyynnn", "yyyynn", "yyyyyn", "nnnnnn"]


def test_a_server_is_dropped_at_the_second_failed_check_in_a_row_and_once(tmp_path):
    r = _lib(tmp_path, '''PORTS=(7001 7002); SEQ="x.xx"                              # the checks of port 7001 in order: x fails, . passes
server_generates() {
  [ "$1" = 7002 ] && return 0
  local n; n=$(cat "$W/n" 2>/dev/null || echo 0); echo $(( n + 1 )) > "$W/n"
  [ "${SEQ:$n:1}" = . ] || { echo "no answer"; return 1; }
}
drop_server() { echo "drop $1 in pass $2 at check $(cat "$W/n")"; }
watch_servers model 3 & WATCH=$!; sleep 3; kill_tree $WATCH; echo "checks of 7001: $(cat "$W/n")"''', WATCH_EVERY="0.2", WATCH_TIMEOUT="9")
    assert r.returncode == 0, r.stderr
    said = [x.split("Z] ", 1)[-1] for x in r.stdout.splitlines()]
    assert said == ["server watch: port 7001 completed no token within 9 s, 1 time(s) in a row: no answer",
                    "server watch: port 7001 completed no token within 9 s, 1 time(s) in a row: no answer",      # a check passed in between
                    "server watch: port 7001 completed no token within 9 s, 2 time(s) in a row: no answer",
                    "drop 7001 in pass 3 at check 4", "checks of 7001: 4"]                                    # a dropped server is not asked again


def test_the_note_of_a_drop_is_a_key_of_its_own_beside_the_invocations(tmp_path):
    cal = str(tmp_path / "cal")
    os.makedirs(cal)
    before = dict(schema="mrgym-run/1", created_utc="2026-01-31T09:00:00Z", invocations=[dict(models=[MODEL])], adapter=dict(name="trained"))
    with open(os.path.join(cal, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(before, f)
    dropped.note(cal, 8003, "2026-01-31T10:00:00Z", 1)
    assert dropped.main(["--records", cal, "--port", "8001", "--utc", "2026-01-31T11:00:00Z", "--pass", "2"]) == 0
    with open(os.path.join(cal, "run_config.json"), encoding="utf-8") as f:
        after = json.load(f)
    assert after.pop("dropped_servers") == [{"port": 8003, "utc": "2026-01-31T10:00:00Z", "pass": 1}, {"port": 8001, "utc": "2026-01-31T11:00:00Z", "pass": 2}]
    assert after == before


# ------------------------------------------------------------------ the check
def _health(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
        return json.load(r)


def test_a_server_that_stands_still_fails_the_check_and_answers_its_other_routes(tmp_path):
    httpd, _ = mixstub.start(0, [(NOWRAP, 2)], {"train": [9000]}, nonce="n1")
    port = httpd.server_address[1]
    try:
        draws = mixstub._RNG.getstate()
        ok = _lib(tmp_path, f'server_generates {port} {MODEL}; echo "rc=$?"')
        assert ok.stdout == "rc=0\n", ok.stdout + ok.stderr
        assert mixstub._RNG.getstate() == draws                                 # the episodes of a job keep their draws
        refused = _lib(tmp_path, f'server_generates {port} policy; echo " rc=$?"')
        assert "The model `policy` does not exist" in refused.stdout and refused.stdout.endswith(" rc=1\n"), refused.stdout
        mixstub.HUNG.set()
        still = _lib(tmp_path, f'server_generates {port} {MODEL}; echo " rc=$?"', WATCH_TIMEOUT="1")
        assert "timed out" in still.stdout and still.stdout.endswith(" rc=1\n"), still.stdout + still.stderr
        assert _health(port) == {"status": "ok", "nonce": "n1"}                 # the connection is accepted and the route answers
    finally:
        mixstub.HUNG.clear()
        httpd.shutdown()


def test_the_check_names_the_adapter_where_one_is_served(tmp_path):
    httpd, _ = mixstub.start(0, [(NOWRAP, 2)], {"train": [9000]}, nonce="n2", served_as={"trained": MODEL})
    port = httpd.server_address[1]
    try:
        r = _lib(tmp_path, f'server_generates {port} trained; echo "rc=$?"; server_generates {port} {MODEL} > /dev/null; echo "rc=$?"')
        assert r.stdout.split() == ["rc=0", "rc=1"], r.stdout + r.stderr
        assert _health(port)["requests"] == {"trained": 1, MODEL: 1}            # counted by the name they carried, as every request
    finally:
        httpd.shutdown()
        mixstub.SERVED_AS.clear()


# ------------------------------------------------------------------ a drop
def test_a_drop_ends_the_server_and_the_processes_of_its_port_with_their_children(tmp_path):
    alive = 'case "$(ps -o stat= -p "$1")" in ""|Z*) echo -n "gone ";; *) echo -n "up ";; esac'        # ended, or ended and not yet collected
    r = _lib(tmp_path, f'''alive() {{ {alive}; }}
PORTS=(7001 7002); : > "$W/out/dropped.txt"
for i in 0 1; do ( sleep 300; : ) & echo $! > "$W/out/server_$i.pid"; echo "${{PORTS[$i]}}" > "$W/out/server_$i.port"; done   # the two servers
PIDS=(); for p in 0 1 2 3; do ( sleep 300; : > "$W/out/next_cell_$p"; sleep 300 ) & PIDS+=($!); done                        # the processes of a pass
sleep 0.5; SERVERS=($(cat "$W"/out/server_0.pid "$W"/out/server_1.pid)); KIDS=(); for x in "${{SERVERS[@]}}" "${{PIDS[@]}}"; do KIDS+=($(pgrep -P "$x")); done
drop_server 7001 2 > "$W/out/said.txt"; sleep 0.5
for x in "${{SERVERS[@]}}" "${{PIDS[@]}}" "${{KIDS[@]}}"; do alive "$x"; done; echo
ls "$W/out" | paste -sd" " -
settle_drops; echo "${{PORTS[*]}}|${{#DROPPED[@]}}"
for x in "${{SERVERS[1]}}" "${{PIDS[1]}}" "${{PIDS[3]}}"; do kill_tree "$x"; done''')
    assert r.returncode == 0, r.stderr
    state, files, settled = r.stdout.splitlines()
    assert state.split() == ["gone", "up"] + ["gone", "up"] * 2 + ["gone", "up"] * 3          # servers, processes, the children of both
    assert files == "dropped.txt progress.status said.txt server_0.port server_1.pid server_1.port"   # no pid file of the server, no further cell
    assert settled == "7002|1"
    said = (tmp_path / "w" / "out" / "said.txt").read_text().splitlines()
    assert said[0].startswith("DROPPED the server on port 7001 in pass 2 of the plan: it completed no token in two checks 120 s apart 20")
    assert said[1].endswith("port 7001: server killed, process(es) 0 2 of the plan ended; their episodes without a completed record are played in the next pass")
    assert (tmp_path / "out" / "runs" / "x" / "progress.status").read_text() == said[0] + "\n"            # the mark is uploaded
    port, utc = (tmp_path / "w" / "out" / "dropped.txt").read_text().split()
    with open(tmp_path / "cal" / "run_config.json", encoding="utf-8") as f:
        assert json.load(f)["dropped_servers"] == [{"port": 7001, "utc": utc, "pass": 2}] and port == "7001"


# ------------------------------------------------------------------ the job
def _env(tmp_path, run_id: str, **more) -> dict:
    return dict(dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"), MRGYM_STUB="1", STUB_SKIP_VENV="1", STUB_PYTHON=sys.executable,
                     RUN_ID=run_id, OUT_URI=str(tmp_path / "out"), REPO_SRC=ROOT, WORK_ROOT=str(tmp_path / "work"), HOLD_S="0", HEARTBEAT_S="0",
                     SYNC_EVERY="1", SUMMARY_EVERY="0", OMP_NUM_THREADS="1", MODEL_HF="stand-in/none", MODEL_NAME=MODEL, CAL_PLAN=f"{NOWRAP}:2",
                     CAL_N="4", CAL_K="2", CAL_WORKERS="1", CAL_PROCS="2", SELFTEST="0", WATCH_EVERY="1", WATCH_TIMEOUT="3"), **more)


def _job(env: dict, timeout: int = 170):
    return subprocess.run(["bash", os.path.join(NODE, "calibrate.sh")], env=env, capture_output=True, text=True, timeout=timeout)


def _passes(out: str) -> list:
    """(pass, summary rc) of every pass the job marked."""
    return [(int(x.split()[1]), int(x.split("summary rc=")[1].split()[0])) for x in out.splitlines() if x.startswith("pass ")]


def _records(run) -> list:
    out = []
    for path in sorted(glob.glob(str(run / "records" / "cal" / "episodes" / "*" / "*" / "*" / "*" / "*" / "record.json"))):
        with open(path, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def _run_config(run) -> dict:
    with open(run / "records" / "cal" / "run_config.json", encoding="utf-8") as f:
        return json.load(f)


def _leftovers(marker: str) -> list:
    out = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True).stdout.splitlines()
    return [x for x in out if marker in x and " ps " not in x]


def test_a_server_that_stands_still_is_dropped_and_the_others_finish_the_plan(tmp_path):
    p = _job(_env(tmp_path, "d1", STUB_SERVERS="2", SIM_HANG_AFTER_S="0"))
    out, run = p.stdout, tmp_path / "out" / "runs" / "d1"
    assert p.returncode == 0, out[-3000:]
    ports = [x for x in out.splitlines() if x.startswith("servers ready")][0].split("(ports ")[1].split(")")[0].split()
    assert len(ports) == 2 and f"the stand-in server on port {ports[0]} stops answering completions" in out
    checks = [x for x in out.splitlines() if "server watch: port" in x]
    assert len(checks) == 2 and all(f"port {ports[0]} completed no token within 3 s" in x and "timed out" in x for x in checks), checks
    assert f"DROPPED the server on port {ports[0]} in pass 1 of the plan" in out
    assert f"port {ports[0]}: server killed, process(es) 0 2 of the plan ended" in out
    assert _passes(out) == [(1, 2), (2, 0)] and "pass 2 of the plan: 8 record(s), summary rc=0" in out      # the pass of the drop, and one on the port left
    note = _run_config(run)["dropped_servers"]
    assert [(d["port"], d["pass"]) for d in note] == [(int(ports[0]), 1)]
    assert "calibration complete: 8 episode record(s); cells in rule: " in out and f"; dropped server port(s): {ports[0]} ({note[0]['utc']})" in out
    recs = _records(run)                                                # every planned episode, each played on the server that was left
    assert len(recs) == 8 and {r["status"] for r in recs} == {"completed"} and {r["provider"] for r in recs} == {f"127.0.0.1:{ports[1]}"}
    assert sorted(r["seed"] for r in recs) == [9000, 9000, 9001, 9001, 9002, 9002, 9003, 9003]
    assert len(calibrate.read_records(str(run / "records" / "cal"), NOWRAP, MODEL)) == 8 and (run / "DONE.txt").exists()
    assert _leftovers(str(tmp_path)) == []


def test_a_job_whose_only_server_stands_still_fails_and_names_it(tmp_path):
    p = _job(_env(tmp_path, "d2", STUB_SERVERS="1", SIM_HANG_AFTER_S="0"))
    out, run = p.stdout, tmp_path / "out" / "runs" / "d2"
    assert p.returncode == 1, out[-3000:]
    port = [x for x in out.splitlines() if x.startswith("servers ready")][0].split("(ports ")[1].split(")")[0]
    failed = (run / "FAILED.txt").read_text()
    assert f"FAILED calibration incomplete after 1 pass: some planned episodes have no completed record (endpoint errors; see cal_p*.log); dropped server port(s): {port} (20" in failed
    assert "Z), no server is left. The finished records and a summary marked INCOMPLETE are uploaded" in failed
    assert _passes(out) == [(1, 2)]                                     # no further pass without a server
    assert not (run / "DONE.txt").exists() and _leftovers(str(tmp_path)) == []


def test_a_job_whose_servers_answer_says_nothing_of_the_watch(tmp_path):
    p = _job(_env(tmp_path, "d3", STUB_SERVERS="2"))
    out, run = p.stdout, tmp_path / "out" / "runs" / "d3"
    assert p.returncode == 0, out[-3000:]
    assert "DROPPED" not in out and "server watch" not in out and "dropped" not in out
    assert sorted(_run_config(run)) == ["created_utc", "invocations", "schema"]
    assert _passes(out) == [(1, 0)] and "pass 1 of the plan: 8 record(s), summary rc=0" in out
    done = (run / "DONE.txt").read_text()
    assert "calibration complete: 8 episode record(s); cells in rule: " in done and "port" not in done
    assert not (tmp_path / "work" / "job_d3" / "out" / "dropped.txt").read_text() and _leftovers(str(tmp_path)) == []
