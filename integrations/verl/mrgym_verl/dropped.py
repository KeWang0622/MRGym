"""A server that a calibration job dropped during its plan (the watch of ``node/calibrate.sh``), noted with the records.

    python -m mrgym_verl.dropped --records RUN/cal --port 8003 --utc 2026-01-31T10:00:00Z --pass 1

appends ``{"port": 8003, "utc": ..., "pass": 1}`` to ``dropped_servers`` of ``RUN/cal/run_config.json``, under the lock of
the runner processes that write the same file. A run that dropped no server has no such key. The episode records name
the server they were played on (``provider``).
"""
from __future__ import annotations

import argparse

from . import lora


def note(cal: str, port: int, utc: str, plan_pass: int) -> None:
    def change(cfg: dict) -> bool:
        cfg.setdefault("dropped_servers", []).append(dict(port=port, utc=utc, **{"pass": plan_pass}))
        return True
    lora.update_run_config(cal, change)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", required=True, help="the records folder of the job (.../cal)")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--utc", required=True, help="when it was dropped")
    ap.add_argument("--pass", dest="plan_pass", type=int, required=True, help="the pass of the plan it was dropped in")
    a = ap.parse_args(argv)
    note(a.records, a.port, a.utc, a.plan_pass)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
