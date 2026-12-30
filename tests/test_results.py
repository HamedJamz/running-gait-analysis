"""Consistency of the published result tables (no raw data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from event_agreement import RES, agreement, contact_counts  # noqa: E402

from rungait.events import force_events, kinematic_events, match_events  # noqa: E402


def test_contact_counts_are_consistent():
    qc, ev, steps = (pd.read_csv(RES / f) for f in ("qc_all.csv", "event_validation.csv", "steps_all.csv"))
    c = contact_counts(qc, ev, steps)
    assert c == {"force_plate_contacts": 7172, "matched_contacts": 7168, "analysed_steps": 7004, "valid_steps": 7004}
    assert c["analysed_steps"] == c["force_plate_contacts"] - 2 * len(qc)   # last contact per side has no next one


def test_agreement_separates_runner_bias_from_scatter():
    rng = np.random.default_rng(0)
    bias = np.repeat(rng.normal(0, 10, 200), 50)
    ev = pd.DataFrame({"subject": np.repeat(np.arange(200), 50), "d_ic_ms": bias + rng.normal(0, 3, 10000)})
    a = agreement(ev, "d_ic_ms", n_boot=500)
    assert a["sd_within_runner_ms"] == pytest.approx(3, rel=0.05)
    assert a["sd_ms"] > 2.5 * a["sd_within_runner_ms"]


def test_both_event_detectors_on_a_synthetic_run():
    """Alternating 0.25 s contacts every 0.4 s: every contact is found, on the right side."""
    rate, analog = 150, 300
    n = 6 * rate
    t, ta = np.arange(n) / rate, np.arange(2 * n) / analog
    fy = np.zeros(2 * n)
    height = {s: np.full(n, 80.0) for s in "RL"}
    for k in range(14):
        ic = 0.2 + 0.4 * k
        on = (ta >= ic) & (ta < ic + 0.25)
        fy[on] = 1500 * np.sin(np.pi * (ta[on] - ic) / 0.25)
        height["RL"[k % 2]][(t >= ic) & (t < ic + 0.25)] = 0.0
    ref = force_events(fy, analog, rate, height)
    test = kinematic_events({s: {m: h for m in ("Heel.Bottom", "MT1", "MT5")} for s, h in height.items()}, rate)
    assert len(ref) == len(test) == 14 and ref.side.tolist() == list("RL" * 7)
    m = match_events(ref, test)
    assert len(m) == 14 and m.d_ic_ms.abs().max() < 25
