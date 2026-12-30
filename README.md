# Running gait analysis from 3D motion capture and force data

An additional technical project outside my Earth observation work. It applies methods also used in geodesy
(least-squares rigid-body transformation, filtering, residual-based quality control) to a public dataset
of 28 runners at three speeds (84 trials).

<p align="center">
  <img src="results/figures/stride_animation.gif" width="560" alt="Reconstructed lower limbs and ground reaction force during one running stride">
</p>

## What the pipeline does

1. Reads C3D files with marker positions (150 Hz) and treadmill force (300 Hz).
2. Finds swapped labels, fills gaps and logs every change (`results/qc_all.csv`).
3. Fits each body segment to its markers by least squares, a 3D Helmert transformation without scale, and
   uses the residual as a quality measure.
4. Computes joint angles, detects foot contacts from force and from markers alone, and derives step metrics.
5. Writes a one-page report per runner ([example](results/reports/RBDS008_report.png)).

**Quality control example.** In two trials the residual of one foot was 46 mm instead of about 1 mm. Testing
all label swaps showed that two marker names were exchanged; correcting them brought it back to 1 mm.

## Comparison with reference data

| Joint angle, 504 curves | Median RMSE | RMSE without offset | Median r |
|---|---|---|---|
| Hip flexion | 2.8° | 2.6° | 0.991 |
| Knee flexion | 5.5° | 5.1° | 0.987 |
| Ankle dorsiflexion | 6.2° | 3.6° | 0.969 |

| Marker-only events, 7,168 contacts | Bias (95 % interval, runners resampled) | RMSE | Range of runner means |
|---|---|---|---|
| Initial contact | −7 ms (−10, −5) | 12 ms | −26 to +6 ms |
| Toe-off | 0 ms (−2, 2) | 7 ms | −13 to +10 ms |

High correlations hide differences of 3° to 6°, so RMSE is the more useful number.

![Joint angles compared with the published curves](results/figures/fig_validation_angles.png)

**This is agreement, not independent validation:**

- The reference angles (published Visual3D results) come from the same marker recordings. They test the
  processing, not the measurement.
- The event thresholds were tuned on a few trials of this dataset, and those trials are part of the 7,168
  contacts. They were not recorded, so they cannot be removed afterwards. A clean test would tune on some
  runners and evaluate on others.
- Extra marker events without a force-plate contact are not counted.

## Contacts, events and steps

| Stage | Count | Why the number changes |
|---|---|---|
| Contacts detected from force | 7,172 | complete contacts of 80–600 ms |
| Matched with a marker event | 7,168 | four contacts have no marker event within 100 ms |
| Analysed steps | 7,004 | the last contact of each foot has no following contact (2 × 84) |

## Effect of speed

From 2.5 to 4.5 m/s, step length rises by 59 % and step frequency by 14 %. Contact time falls from 269 to
194 ms. The analysis is exploratory: 14 metrics, no correction for multiple tests
([`results/SPEED_EFFECTS.md`](results/SPEED_EFFECTS.md)).

![Effect of running speed](results/figures/fig_speed_effects.png)

## Limitations

- Healthy, mostly male runners on a treadmill; no clinical norms.
- Angles depend on the segment model; the ankle has a constant offset of about 5° to Visual3D.
- Joint moments are not computed.
- Asymmetry thresholds in the reports are illustrative.
- **Educational project, not a medical device or clinical assessment.**

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest                       # no raw data needed
python scripts/event_agreement.py      # no raw data needed

python scripts/download_data.py        # ~230 MB from Figshare
python scripts/run_all.py              # all 84 trials
python scripts/validate.py             # comparison with the references
python scripts/speed_effects.py
python scripts/make_reports.py
```

Every processing choice is explained in [`docs/methods.md`](docs/methods.md). The package also contains a
scorer for the KOOS knee questionnaire (`examples/koos_demo.py`, synthetic data). The tests run with Python
3.12 and 3.13; the raw-data steps were not repeated in the December 2026 revision.

## Origin of the components

| Component | Origin |
|---|---|
| Recordings and reference curves | Fukuchi, Fukuchi & Duarte (2017), *PeerJ* 5:e3298, data [10.6084/m9.figshare.4543435](https://doi.org/10.6084/m9.figshare.4543435) (CC BY 4.0) |
| Rigid-body fit, hip joint centre, foot-strike thresholds, residual analysis | published methods, cited in `docs/methods.md` |
| C3D reading | `ezc3d` |
| Pipeline, quality control, comparisons, reports | this project |

The December 2026 revision (event agreement, tests and documentation) was made with the help of an AI
assistant (Claude, Anthropic).

Code: MIT.

Hamed Jamalzehi, Graduate Student, Geodesy and Geoinformation Science, TU Berlin
