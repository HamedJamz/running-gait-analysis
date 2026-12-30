"""Agreement of marker-only and force-plate events, from the tables in results/ (no raw data).

Contacts of one runner are not independent, so the spread is split into a part between
runners and a part within runners, and the interval of the bias resamples whole runners.

Usage: python scripts/event_agreement.py  ->  results/event_agreement.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
EVENTS = {"d_ic_ms": "initial contact", "d_to_ms": "toe-off"}


def agreement(ev: pd.DataFrame, column: str, n_boot: int = 5000, seed: int = 0) -> dict:
    """Bias, RMSE and variance components of one event difference (marker - force, ms)."""
    d = ev[column]
    groups = ev.groupby("subject")[column]
    means = groups.mean().to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(means), size=(n_boot, len(means)))
    lo, hi = np.percentile(means[pick].mean(axis=1), [2.5, 97.5])
    return {"event": EVENTS[column], "n_contacts": len(d), "n_runners": len(means),
            "bias_ms": d.mean(), "bias_ci95_low": lo, "bias_ci95_high": hi,
            "sd_ms": d.std(), "rmse_ms": np.sqrt((d ** 2).mean()),
            "sd_within_runner_ms": np.sqrt(groups.var().mean()),
            "runner_bias_min_ms": means.min(), "runner_bias_max_ms": means.max()}


def contact_counts(qc: pd.DataFrame, ev: pd.DataFrame, steps: pd.DataFrame) -> dict:
    """From detected contacts to matched events and analysed steps."""
    return {"force_plate_contacts": int(qc.n_contacts.sum()), "matched_contacts": len(ev),
            "analysed_steps": len(steps), "valid_steps": int(steps.valid.sum())}


def main():
    ev = pd.read_csv(RES / "event_validation.csv")
    table = pd.DataFrame([agreement(ev, c) for c in EVENTS]).round(1)
    table.to_csv(RES / "event_agreement.csv", index=False)
    print(table.T.to_string(header=False))
    print(contact_counts(pd.read_csv(RES / "qc_all.csv"), ev, pd.read_csv(RES / "steps_all.csv")))


if __name__ == "__main__":
    main()
