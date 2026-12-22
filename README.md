# Robotics Model Quality Lab

A small, reproducible **simulation-only** portfolio experiment for learning a two-joint planar robot arm reaching policy, validating synthetic training data and selecting a model by closed-loop evaluation. Developed with AI-assisted coding. This is not a deployed robotics system and has not been validated on real hardware.

## Run locally (Python 3.11 or 3.12)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python train.py
```

The default experiment trains three MLP regressors with different hyperparameters and produces `results/metrics.json` and `results/policy.joblib`. The serialized checkpoint is generated locally; do not load untrusted joblib files. No GPU is needed.

## Experiment design

- **Environment:** kinematic two-link planar arm, bounded joint increments. Reach goals generated near start configurations; no real hardware, contact, collisions, dynamics, vision or sensor noise.
- **Expert:** damped Jacobian inverse controller generates joint-increment labels from current joint angles and Cartesian goal.
- **Learning:** supervised behavioral cloning with standardized input features (joint sine/cosine and goal displacement), two action outputs, a neural MLP, and early stopping.
- **Data quality:** seeded corruption injects missing values, impossible joint increments and exact duplicates. Cleaning rejects those rows before training. This is a designed synthetic audit, not evidence of detecting arbitrary real-world bad data.
- **Selection:** compare three hidden-layer/regularization configurations on 200 validation rollouts, selecting highest goal-reaching rate and then lowest mean terminal distance. The independent 300-episode test set is evaluated only after selection. Separate seeds are used for training, validation and test.
- **Metrics:** goal reached within 0.06 normalized length units in at most 60 updates, final error, P95 error, failure counts and action MAE. The expert and zero-action controls are baselines.

## Recorded local results

| Dataset quality measure | Count |
|---|---:|
| Raw samples | 12,600 |
| Nonfinite features or actions | 600 |
| Out-of-bounds actions | 600 |
| Duplicate rows | 600 |
| Retained | 10,800 |

| Validation candidate | Success |
|---|---:|
| MLP 32,32; alpha .001 | 80.5% |
| MLP 64,64; alpha .001 | 95.0% |
| MLP 64,64; alpha .01 | 93.0% |

| Held-out policy | Goal-reaching success |
|---|---:|
| Selected MLP | 95.0% (285/300) |
| Expert controller | 100% (300/300) |
| Zero action | 0.67% (2/300) |

The selected configuration obtained a mean final error of 0.0503 normalized length units and test action MAE of 0.0166 radians per update. Fifteen test rollouts failed. These results are specific to the synthetic, local reaching distribution and may vary slightly by library/platform. They do **not** establish generalization or hardware safety.

## Tests and reproducibility

Three local unit tests passed: forward kinematics, known-corruption audit counts, and expert rollout success. The supplied GitHub Actions workflow runs the tests and a smaller training smoke test on push or pull request; hosted CI has not yet been run.

## Suggested follow-up work

Analyze failures by start joint configuration and near-singularity conditions; test distribution shifts, introduce sensor noise and trajectory sequences; compare against alternative policy architectures; integrate a physics simulator before any hardware experiments. Real-robot use requires additional safeguards and validation.

## Repository layout

- `train.py`: data generation, checks, model training, scoring and checkpoint export.
- `test_quality.py`: regression checks.
- `results/metrics.json`: actual local benchmark results.
- `requirements.txt`: runtime dependencies.
- `.github/workflows/ci.yml`: hosted smoke test definition.
