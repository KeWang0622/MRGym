"""The task addendum of a calibration job (``CAL_ADDENDUM_URI`` of ``node/calibrate.sh``): an experimenter's text that
``mrgym run-agent`` adds to the task statement of named environments and levels (``mrgym.agents.runner.load_addendum``).

    python -m mrgym_verl.addendum --records CAL [--records CAL ...] [--file FILE]

One records folder, one task addendum, or none. FILE is the addendum of the job (without it the job has none): it is
checked, and compared with ``run_config.json`` of every records folder (a directory or a URI) by the runner's rule
(``runner.addendum_problem``). Prints the addendum and the cells it has texts for. Exit code 3 with the reason when
the file cannot be used or the job must not play into one of the folders.
"""
from __future__ import annotations

import argparse
import json
import sys

import mrgym
from mrgym.agents import runner

from . import instances, store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", action="append", required=True, help="a records folder (.../cal): a directory or a URI; repeatable")
    ap.add_argument("--file", default=None, help="the addendum file of the job; without it the job has none")
    a = ap.parse_args(argv)
    try:
        addendum = runner.load_addendum(a.file) if a.file else None
        for records in a.records:
            text = store.Store(records).get_text("run_config.json")
            refused = runner.addendum_problem(json.loads(text) if text else None, addendum, records)
            if refused:
                raise mrgym.Error(refused)
    except (mrgym.Error, ValueError) as e:
        print(e, file=sys.stderr)
        return 3
    if addendum:
        print(f"{runner.addendum_name(addendum)}: texts for {instances.arms_text(sorted(addendum['texts']))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
