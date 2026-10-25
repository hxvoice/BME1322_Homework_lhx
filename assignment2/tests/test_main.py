"""Tests for the shared evaluation helper and CLI wiring (Assignment 2).

Expected metric values come from PLAN section 7.2 and are computed by hand.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import main
from main import evaluate_predictions


def grid_image(grid):
    return np.asarray(grid, dtype=np.uint8).reshape(1, 784)


def half_image(top_half=True):
    grid = np.zeros((28, 28), dtype=np.uint8)
    rows = slice(0, 14) if top_half else slice(14, 28)
    grid[rows, :] = 255
    return grid_image(grid)


def test_evaluate_predictions_matches_hand_computed_values():
    result = evaluate_predictions(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 1]))

    matrix = np.array(result["confusion_matrix"])
    expected = np.zeros((10, 10), dtype=int)
    expected[0, 0] = 1
    expected[0, 1] = 1
    expected[1, 1] = 1
    expected[2, 1] = 1
    assert np.array_equal(matrix, expected)

    assert result["accuracy"] == pytest.approx(1 / 2)
    assert result["macro_precision"] == pytest.approx(2 / 15)
    assert result["macro_recall"] == pytest.approx(3 / 20)
    assert result["macro_f1"] == pytest.approx(7 / 60)


def test_confusion_matrix_shape_order_and_json_output():
    y_true = np.array([0, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 1])
    result = evaluate_predictions(y_true, y_pred)

    matrix = np.array(result["confusion_matrix"])
    assert matrix.shape == (10, 10)
    assert matrix.sum() == 4
    assert matrix[0, 1] == 1  # rows are true labels, columns are predictions
    assert all(isinstance(value, int) for row in result["confusion_matrix"] for value in row)

    parsed = json.loads(json.dumps(result))
    assert parsed["confusion_matrix"] == result["confusion_matrix"]


def test_perfect_predictions_give_full_scores():
    labels = np.arange(10)
    result = evaluate_predictions(labels, labels)

    assert result["accuracy"] == pytest.approx(1.0)
    assert result["macro_precision"] == pytest.approx(1.0)
    assert result["macro_recall"] == pytest.approx(1.0)
    assert result["macro_f1"] == pytest.approx(1.0)
    assert np.trace(np.array(result["confusion_matrix"])) == 10


def test_macro_metrics_always_average_all_ten_classes():
    result = evaluate_predictions(np.array([0, 0]), np.array([0, 0]))

    # Only class 0 is present, but every macro metric still divides by ten.
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["macro_precision"] == pytest.approx(1 / 10)
    assert result["macro_recall"] == pytest.approx(1 / 10)
    assert result["macro_f1"] == pytest.approx(1 / 10)


@pytest.mark.parametrize(
    "y_true, y_pred",
    [
        (np.array([]), np.array([])),  # empty
        (np.array([0, 1]), np.array([0])),  # length mismatch
        (np.array([[0], [1]]), np.array([0, 1])),  # two-dimensional
        (np.array([0, 10]), np.array([0, 1])),  # label above range
        (np.array([0, 1]), np.array([0, -1])),  # negative label
        (np.array([0, 1.5]), np.array([0, 1])),  # non-integer label
        (np.array([0, 1]), np.array([0.0, np.nan])),  # non-finite label
    ],
)
def test_evaluate_predictions_rejects_invalid_labels(y_true, y_pred):
    with pytest.raises(ValueError):
        evaluate_predictions(y_true, y_pred)


def test_cli_defaults_and_flags():
    parser = main.build_parser()

    defaults = parser.parse_args([])
    assert defaults.smoke is False
    assert defaults.alpha == 1.0
    assert defaults.data_dir is None

    assert parser.parse_args(["--smoke"]).smoke is True
    assert parser.parse_args(["--alpha", "0.5"]).alpha == 0.5
    assert parser.parse_args(["--data-dir", "some/dir"]).data_dir == Path("some/dir")


def test_default_data_dir_is_next_to_main():
    resolved = main.resolve_data_dir(None)
    assert resolved == Path(main.__file__).resolve().parent / "mnist"
    assert main.resolve_data_dir("relative/path") == Path("relative/path")


def test_help_exits_without_loading_data(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main.build_parser().parse_args(["--help"])
    assert excinfo.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_smoke_sizes_match_the_plan():
    assert main.SMOKE_TRAIN_SAMPLES == 2000
    assert main.SMOKE_TEST_SAMPLES == 200


def test_save_results_flag_and_mutual_exclusion(capsys):
    parser = main.build_parser()
    assert parser.parse_args([]).save_results is False
    assert parser.parse_args(["--save-results"]).save_results is True

    with pytest.raises(SystemExit) as excinfo:
        main.main(["--save-results", "--smoke"])

    assert excinfo.value.code == 2
    assert "--save-results cannot be combined with --smoke" in capsys.readouterr().err


def test_run_reports_expected_structure(monkeypatch):
    X_train = np.vstack(
        [half_image(True), half_image(False), half_image(True), half_image(False)]
    )
    y_train = np.array([1, 2, 1, 2])
    X_test = np.vstack([half_image(True), half_image(False)])
    y_test = np.array([1, 2])

    monkeypatch.setattr(
        main,
        "load_mnist",
        lambda data_dir: (X_train, y_train, X_test, y_test),
    )

    report = main.run(Path("unused"), 1.0, False)

    assert report["mode"] == "full"
    assert report["n_train"] == 4
    assert report["n_test"] == 2
    assert report["alpha"] == 1.0
    assert set(report["models"]) == {"naive_bayes", "bayes_net"}

    for metrics in report["models"].values():
        assert set(metrics) == {
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "confusion_matrix",
        }
        matrix = np.array(metrics["confusion_matrix"])
        assert matrix.shape == (10, 10)
        assert matrix.sum() == 2
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            assert np.isfinite(metrics[key])
            assert 0.0 <= metrics[key] <= 1.0

    json.dumps(report)  # the whole report must stay JSON serialisable

