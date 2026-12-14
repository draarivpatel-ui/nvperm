import csv
import json
import numpy as np
import pytest

from nvperm import __version__, bh_fdr, freedman_lane, generate_cohort, holm_fwer
from nvperm.cli import main


def test_version_is_030():
    assert __version__ == "0.3.0"


def test_holm_fwer_exact_values_ties_and_shape():
    p = np.array([0.04, 0.01, 0.03, 0.005, 0.03])
    # Sorted: 0.005*5=0.025, 0.01*4=0.04, 0.03*3=0.09, 0.03*2=0.06->max 0.09, 0.04*1=0.04->max 0.09
    expected = np.array([0.09, 0.04, 0.09, 0.025, 0.09])
    got = holm_fwer(p)
    assert np.allclose(got, expected)
    assert np.all(got >= bh_fdr(p) - 1e-15)
    # 2D shape preservation
    grid = p.reshape(1, 5)
    assert holm_fwer(grid).shape == (1, 5)
    assert np.allclose(holm_fwer(grid), expected.reshape(1, 5))


@pytest.mark.parametrize("bad", [
    [],
    0.5,
    [0.1, np.nan],
    [0.1, np.inf],
    [-0.01, 0.2],
    [0.2, 1.01],
])
def test_holm_fwer_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError, match="pvalues"):
        holm_fwer(bad)


@pytest.mark.parametrize("x_scale,y_scale", [
    (1e160, 1.0),
    (1e-160, 1.0),
    (1.0, 1e160),
    (1.0, 1e-160),
    (1e160, 1e160),
])
@pytest.mark.parametrize("statistic", ["studentized", "hc3", "partial_correlation"])
def test_freedman_lane_scale_invariance_at_extreme_units(x_scale, y_scale, statistic):
    rng = np.random.default_rng(303)
    n = 28
    c = rng.normal(size=(n, 2))
    x0 = rng.normal(size=n)
    y0 = 0.7 * x0[:, None] + rng.normal(scale=0.5, size=(n, 3))

    base = freedman_lane(y0, x0, c, n_permutations=49, statistic=statistic, random_state=77)
    scaled = freedman_lane(
        y0 * y_scale, x0 * x_scale, c, n_permutations=49, statistic=statistic, random_state=77
    )
    assert np.allclose(scaled.statistic, base.statistic, rtol=1e-10, atol=1e-12)
    assert np.allclose(scaled.pvalues, base.pvalues, rtol=0, atol=0)
    assert np.allclose(scaled.effect, base.effect * (y_scale / x_scale), rtol=1e-10, atol=0)
    assert np.allclose(scaled.standard_error, base.standard_error * (y_scale / x_scale), rtol=1e-10, atol=0)


def test_freedman_lane_rejects_nonfinite_raw_effect_overflow():
    rng = np.random.default_rng(404)
    n = 20
    x = rng.normal(size=n) * 1e-200
    y = rng.normal(size=(n, 2)) * 1e200
    with pytest.raises(ValueError, match="not finite"):
        freedman_lane(y, x, n_permutations=9, random_state=1)


@pytest.mark.parametrize("method", ["pairs", "wild"])
def test_cli_run_nested_alpha_grid_bootstrap_and_plots(tmp_path, method):
    cohort = generate_cohort(36, 6, n_networks=3, random_state=101)
    inp = tmp_path / "cohort.npz"
    cohort.save(inp)
    out = tmp_path / f"report_{method}.json"
    csv_path = tmp_path / f"edges_{method}.csv"
    eff_png = tmp_path / f"effects_{method}.png"
    cv_png = tmp_path / f"cv_{method}.png"

    rc = main([
        "run", "--input", str(inp), "--output", str(out), "--csv", str(csv_path),
        "--permutations", "19", "--cv-permutations", "9", "--folds", "3",
        "--alpha-grid", "0.5,2.0,10.0", "--inner-folds", "3",
        "--bootstrap", "25", "--bootstrap-method", method, "--ci-level", "0.9",
        "--plot-effects", str(eff_png), "--plot-cv", str(cv_png),
        "--seed", "42",
    ])
    assert rc == 0
    report = json.loads(out.read_text())
    assert report["bootstrap"]["method"] == ("pairs" if method == "pairs" else "wild_rademacher")
    assert report["bootstrap"]["confidence_level"] == pytest.approx(0.9)
    assert len(report["bootstrap"]["ci_low"]) == 15
    assert len(report["cross_validation"]["selected_alphas"]) == 3
    assert all(a in (0.5, 2.0, 10.0)
               for a in report["cross_validation"]["selected_alphas"])
    with csv_path.open() as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [
            "feature", "effect", "ci_low", "ci_high", "statistic", "pvalue", "pvalue_max_t", "qvalue"
        ]
        rows = list(reader)
    assert len(rows) == 15
    assert float(rows[0]["ci_low"]) == pytest.approx(report["bootstrap"]["ci_low"][0])
    assert eff_png.is_file() and eff_png.stat().st_size > 1000
    assert cv_png.is_file() and cv_png.stat().st_size > 1000


@pytest.mark.parametrize("extra_args,match", [
    (["--alpha-grid", ""], "alpha-grid"),
    (["--alpha-grid", "1.0,-2.0"], "positive"),
    (["--alpha-grid", "abc"], "alpha-grid"),
    (["--bootstrap", "1"], "--bootstrap"),
    (["--bootstrap", "-5"], "--bootstrap"),
    (["--bootstrap", "10", "--ci-level", "1.2"], "confidence_level"),
])
def test_cli_v030_invalid_flags_exit_two_without_traceback(tmp_path, capsys, extra_args, match):
    inp = tmp_path / "cohort.npz"
    generate_cohort(24, 6, random_state=7).save(inp)
    with pytest.raises(SystemExit) as failure:
        main(["run", "--input", str(inp), "--permutations", "5", "--cv-permutations", "3",
              "--folds", "3", *extra_args])
    assert failure.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("nvperm error: ")
    assert "Traceback" not in err
    assert match in err
