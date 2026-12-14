# Changelog

## 0.3.0, December 13, 2026

- Add Holm-Bonferroni step-down familywise error rate adjustment (`holm_fwer`) alongside `bh_fdr`, preserving input shape and ties.
- Normalize exposure and outcomes by maximum absolute magnitude in `FreedmanLane` before centering and taking norms, matching the overflow-safe scaling used in `nvperm.bootstrap`.
- Extend `nvperm run` CLI with `--alpha-grid` and `--inner-folds` for nested ridge tuning, `--bootstrap`, `--bootstrap-method` (`pairs` or `wild`), and `--ci-level` for pointwise intervals in JSON and CSV outputs, plus optional `--plot-effects` and `--plot-cv` figure exports.

## 0.2.0, November 23, 2026

- Add pointwise adjusted-effect intervals using a participant pairs bootstrap within strata and a fixed-design Rademacher wild bootstrap.
- Tune ridge penalties inside each outer training fold and repeat tuning for each permutation draw. Per-fold audits report the selected penalty and candidate errors.
- Add optional Matplotlib views of adjusted effects and out-of-fold predictions, plus a synthetic neurovascular workflow tutorial.
- Test the plotting extra in CI and include the PEP 561 marker in source and wheel distributions.

## 0.1.0 local draft, November 14, 2026

The Round 1 corrections unify the retained nuisance SVD space across CV fits, rank reporting, held-out prediction and permutation refits. CLI validation now checks optional subject labels and fold/group compatibility and rejects unsupported, empty and corrupt containers with exit code 2. Deterministic regressions cover nearly duplicated confounds and the reported malformed inputs. Usage documentation explicitly excludes a predicted physiology outcome and its derived interactions from predictors.

This first local version includes rank-aware Freedman-Lane inference, exhaustive and Monte Carlo within-block permutations, ordinary/HC3 studentization, shared max-T and BH adjustment, training-only ridge and signed-network CPM, fold-restricted conditional nulls, neurovascular feature extraction, a controlled synthetic generator and a JSON/CSV CLI.

The release includes direct numerical comparisons, null calibration and held-out mutation tests, a reproducible synthetic benchmark, JOSS manuscript draft and study documentation. Human review, public development history, real-cohort validation and publication remain future steps.

