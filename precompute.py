"""Run the slow parts once and save them to data/, so the dashboard opens in seconds.

    python precompute.py

Creates data/sim_sqi.json.gz, data/sim_nosqi.json.gz and data/real.json.
Re-run it whenever neuroband_analysis.py changes."""
import contextlib
import gzip
import io
import json
from pathlib import Path

import numpy as np

import neuroband_analysis as nb

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def plain(x):
    """Make numpy scalars / NaN JSON-safe."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def sim_payload(use_sqi):
    res = nb.run_closed_loop(use_sqi=use_sqi, verbose=False)
    return plain({
        "log": res["log"],
        "commands": res["commands"],
        "episodes": res["episodes"],
        "learner_value": dict(res["learner"].value),
        "learner_n": dict(res["learner"].n),
        "recovery_checks": res["recovery_checks"],
    })


def main():
    DATA.mkdir(exist_ok=True)
    for use_sqi, name in ((True, "sim_sqi"), (False, "sim_nosqi")):
        with gzip.open(DATA / f"{name}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(sim_payload(use_sqi), f)
        print("saved", name)
    nb.OUT_DIR = str(HERE / "figures")
    with contextlib.redirect_stdout(io.StringIO()):
        real = nb.validate_on_real_ppg()
    (DATA / "real.json").write_text(json.dumps(plain(real), indent=1), encoding="utf-8")
    print("saved real.json")


if __name__ == "__main__":
    main()
