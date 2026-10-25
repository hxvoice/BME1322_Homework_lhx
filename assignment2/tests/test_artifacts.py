"""Tests for the Phase 3 artefacts, using small synthetic predictions.

No MNIST data is loaded and no model is trained here: ``save_artifacts`` is
called with an explicit report/bundle so the JSON, NPZ and figure wiring can be
checked quickly and deterministically.
"""

import json

import numpy as np
import pytest

import main
from main import evaluate_predictions


def _image(offset):
    grid = np.zeros((28, 28), dtype=np.uint8)
    grid[offset:offset + 6, :] = 255
    return grid.reshape(1, 784)


def _bundle():
    images = np.vstack([_image(index) for index in range(6)])
    y_true = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    predictions = {
        "naive_bayes": np.array([0, 1, 3, 3, 5, 4], dtype=np.int64),
        "bayes_net": np.array([0, 7, 2, 8, 4, 6], dtype=np.int64),
    }
    return {"images": images, "y_true": y_true, "predictions": predictions}


def _report(bundle):
    return {
        "mode": "full",
        "n_train": 60000,
        "n_test": int(bundle["y_true"].size),
        "alpha": 1.0,
        "models": {
            name: evaluate_predictions(bundle["y_true"], values)
            for name, values in bundle["predictions"].items()
        },
    }


def test_confused_pairs_sort_by_total_then_indices():
    matrix = np.zeros((10, 10), dtype=np.int64)
    matrix[4, 9], matrix[9, 4] = 5, 2  # total 7
    matrix[3, 5], matrix[5, 3] = 4, 3  # total 7
    matrix[7, 8] = 6  # total 6
    matrix[0, 1], matrix[1, 0] = 1, 1  # total 2

    pairs = main._confused_pairs(matrix)

    assert len(pairs) == 3
    assert pairs[0] == {
        "low": 3,
        "high": 5,
        "low_to_high": 4,
        "high_to_low": 3,
        "total": 7,
    }
    assert (pairs[1]["low"], pairs[1]["high"], pairs[1]["total"]) == (4, 9, 7)
    assert (pairs[2]["low"], pairs[2]["high"], pairs[2]["total"]) == (7, 8, 6)


def test_save_artifacts_writes_consistent_outputs(tmp_path):
    bundle = _bundle()
    report = _report(bundle)
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"

    enriched = main.save_artifacts(
        report, bundle, results_dir=results_dir, figures_dir=figures_dir
    )

    saved = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    assert set(saved) == {
        "mode",
        "n_train",
        "n_test",
        "alpha",
        "models",
        "configuration",
        "environment",
        "analysis",
    }
    assert saved["mode"] == "full"
    assert (saved["n_train"], saved["n_test"], saved["alpha"]) == (60000, 6, 1.0)
    for name in ("naive_bayes", "bayes_net"):
        assert saved["models"][name] == enriched["models"][name]
        assert saved["models"][name] == report["models"][name]

    configuration = saved["configuration"]
    assert configuration["naive_bayes"]["binarize_threshold"] == 128
    assert configuration["bayes_net"]["feature_names"][0] == "top_density"
    assert configuration["bayes_net"]["feature_parents"][1] == [0]
    assert configuration["bayes_net"]["cuts"][6] == [0.5, 0.8, 1.2]
    assert set(saved["environment"]) == {"python", "numpy", "matplotlib"}

    # The file must stay strict JSON (no NaN / Infinity).
    json.dumps(saved, allow_nan=False)

    with np.load(results_dir / "predictions.npz") as data:
        assert set(data.files) == {"sample_index", "y_true", "naive_bayes", "bayes_net"}
        for key in data.files:
            assert data[key].shape == (6,)
            assert data[key].dtype == np.int64
        assert np.array_equal(data["sample_index"], np.arange(6))
        assert np.array_equal(data["y_true"], bundle["y_true"])
        assert np.array_equal(data["naive_bayes"], bundle["predictions"]["naive_bayes"])
        assert np.array_equal(data["bayes_net"], bundle["predictions"]["bayes_net"])

        for name in ("naive_bayes", "bayes_net"):
            recomputed = evaluate_predictions(data["y_true"], data[name])
            assert recomputed == saved["models"][name]

    expected_figures = {
        "bayes_net_structure.png",
        "confusion_naive_bayes.png",
        "confusion_bayes_net.png",
        "errors_naive_bayes.png",
        "errors_bayes_net.png",
    }
    assert {path.name for path in figures_dir.iterdir()} == expected_figures
    for name in expected_figures:
        assert (figures_dir / name).stat().st_size > 1000

    analysis = saved["analysis"]
    assert analysis["misclassified_samples"]["naive_bayes"] == [2, 4, 5]
    assert analysis["misclassified_samples"]["bayes_net"] == [1, 3, 5]
    assert analysis["confused_pairs"]["naive_bayes"][0]["total"] > 0


def test_save_artifacts_keeps_unrelated_files(tmp_path):
    bundle = _bundle()
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    results_dir.mkdir()
    figures_dir.mkdir()
    (results_dir / "keep.txt").write_text("keep", encoding="utf-8")
    (figures_dir / "keep.txt").write_text("keep", encoding="utf-8")

    main.save_artifacts(
        _report(bundle), bundle, results_dir=results_dir, figures_dir=figures_dir
    )

    assert (results_dir / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (figures_dir / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_plotting_rejects_empty_error_set(tmp_path):
    import plotting

    with pytest.raises(ValueError):
        plotting.plot_error_examples(
            np.zeros((0, 784), dtype=np.uint8),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            "Naive Bayes",
            tmp_path / "errors.png",
        )
