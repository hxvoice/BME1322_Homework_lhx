"""Training, prediction and evaluation entry point for BME1322 Assignment 2.

The module exposes two reusable pieces:

* ``evaluate_predictions(y_true, y_pred)`` - accuracy, macro precision/recall/F1
  and a 10x10 confusion matrix, implemented with NumPy only.
* ``main(argv)`` - a small argparse CLI that trains both course models on the
  same data and prints one JSON object to stdout.

Importing the module has no side effects; data is only loaded when ``main`` (or
``run``) is called, so ``--help`` works without the MNIST files.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from bayes_net import (
    FEATURE_CUTS,
    FEATURE_NAMES,
    FEATURE_PARENTS,
    FEATURE_STATES,
    BayesNetClassifier,
)
from mnist.mnist_loader import load_mnist
from naive_bayes import BINARIZE_THRESHOLD, NaiveBayesClassifier

N_CLASSES = 10
SMOKE_TRAIN_SAMPLES = 2000
SMOKE_TEST_SAMPLES = 200


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide element-wise, returning 0 wherever the denominator is 0."""
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator > 0.0,
    )


def _validate_evaluation_labels(values, name: str) -> np.ndarray:
    """Return ``values`` as an int64 label vector, rejecting invalid input."""
    labels = np.asarray(values)
    if labels.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if labels.size == 0:
        raise ValueError(f"{name} must not be empty")
    if np.iscomplexobj(labels) or not np.issubdtype(labels.dtype, np.number):
        raise ValueError(f"{name} must contain integer class labels in 0..9")
    numeric = labels.astype(np.float64)
    if not np.all(np.isfinite(numeric)) or np.any(numeric != np.round(numeric)):
        raise ValueError(f"{name} must contain integer class labels in 0..9")
    if np.any(numeric < 0.0) or np.any(numeric > N_CLASSES - 1):
        raise ValueError(f"{name} labels must lie within [0, {N_CLASSES - 1}]")
    return numeric.astype(np.int64)


def evaluate_predictions(y_true, y_pred):
    """Compute accuracy, macro precision/recall/F1 and the confusion matrix.

    The confusion matrix is 10x10 with true labels on rows and predicted labels
    on columns, both ordered 0-9.  Every macro metric averages all ten classes,
    even when some classes are absent from the data.  Precision, recall and F1
    are defined as 0 when their denominator is 0.

    Returns
    -------
    dict
        JSON-serialisable metrics dictionary.
    """
    true_labels = _validate_evaluation_labels(y_true, "y_true")
    predicted_labels = _validate_evaluation_labels(y_pred, "y_pred")
    if true_labels.shape[0] != predicted_labels.shape[0]:
        raise ValueError("y_true and y_pred must contain the same number of labels")

    flat_index = true_labels * N_CLASSES + predicted_labels
    matrix = np.bincount(flat_index, minlength=N_CLASSES * N_CLASSES).reshape(
        N_CLASSES, N_CLASSES
    )

    true_positives = np.diag(matrix).astype(np.float64)
    predicted_totals = matrix.sum(axis=0).astype(np.float64)
    actual_totals = matrix.sum(axis=1).astype(np.float64)

    precision = _safe_divide(true_positives, predicted_totals)
    recall = _safe_divide(true_positives, actual_totals)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)

    total = float(true_labels.shape[0])
    return {
        "accuracy": float(true_positives.sum() / total),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def _confused_pairs(matrix, limit: int = 3):
    """Return the most frequent unordered digit pairs, skipping zero counts."""
    counts = np.asarray(matrix, dtype=np.int64)
    pairs = []
    for low in range(N_CLASSES):
        for high in range(low + 1, N_CLASSES):
            forward = int(counts[low, high])
            backward = int(counts[high, low])
            total = forward + backward
            if total > 0:
                pairs.append(
                    {
                        "low": low,
                        "high": high,
                        "low_to_high": forward,
                        "high_to_low": backward,
                        "total": total,
                    }
                )
    pairs.sort(key=lambda pair: (-pair["total"], pair["low"], pair["high"]))
    return pairs[:limit]


def _configuration(alpha: float) -> dict:
    """Describe the fixed configuration using the live model constants."""
    return {
        "alpha": float(alpha),
        "naive_bayes": {"binarize_threshold": int(BINARIZE_THRESHOLD)},
        "bayes_net": {
            "feature_names": list(FEATURE_NAMES),
            "feature_states": int(FEATURE_STATES),
            "cuts": [list(cuts) for cuts in FEATURE_CUTS],
            "feature_parents": [list(parents) for parents in FEATURE_PARENTS],
            "root_node": "Y",
            "class_count": int(N_CLASSES),
        },
    }


def save_artifacts(report, bundle, results_dir=None, figures_dir=None):
    """Write metrics.json, predictions.npz and the five figures.

    All artefacts come from the single prediction pass stored in ``bundle``;
    nothing is retrained here and no unrelated file is removed.
    """
    import matplotlib

    import plotting

    base_dir = Path(__file__).resolve().parent
    results_dir = Path(results_dir) if results_dir is not None else base_dir / "results"
    figures_dir = Path(figures_dir) if figures_dir is not None else base_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    images = bundle["images"]
    y_true = np.asarray(bundle["y_true"], dtype=np.int64)
    predictions = {
        name: np.asarray(values, dtype=np.int64)
        for name, values in bundle["predictions"].items()
    }
    sample_index = np.arange(y_true.shape[0], dtype=np.int64)

    analysis = {"confused_pairs": {}, "misclassified_samples": {}}
    for name in ("naive_bayes", "bayes_net"):
        matrix = np.asarray(report["models"][name]["confusion_matrix"], dtype=np.int64)
        errors = np.flatnonzero(predictions[name] != y_true)
        analysis["confused_pairs"][name] = _confused_pairs(matrix)
        analysis["misclassified_samples"][name] = [int(index) for index in errors[:3]]

    enriched = dict(report)
    enriched["configuration"] = _configuration(report["alpha"])
    enriched["environment"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    enriched["analysis"] = analysis

    with open(results_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(enriched, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    np.savez(
        results_dir / "predictions.npz",
        sample_index=sample_index,
        y_true=y_true,
        naive_bayes=predictions["naive_bayes"],
        bayes_net=predictions["bayes_net"],
    )

    plotting.plot_bayes_net_structure(figures_dir / "bayes_net_structure.png")
    labels = {"naive_bayes": "Naive Bayes", "bayes_net": "Bayesian Network"}
    for name, label in labels.items():
        plotting.plot_confusion_matrix(
            np.asarray(report["models"][name]["confusion_matrix"], dtype=np.int64),
            label,
            figures_dir / f"confusion_{name}.png",
        )
        selected = np.asarray(analysis["misclassified_samples"][name], dtype=np.int64)
        plotting.plot_error_examples(
            images[selected],
            selected,
            y_true[selected],
            predictions[name][selected],
            label,
            figures_dir / f"errors_{name}.png",
        )
    return enriched


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser used by ``main``."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Train and evaluate the Assignment 2 Naive Bayes and Bayesian "
            "network classifiers on MNIST."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="MNIST directory (default: the 'mnist' folder next to this file)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="additive smoothing coefficient (default: 1.0)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "evaluate on the first 2000 training and first 200 test images "
            "instead of the full split"
        ),
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help=(
            "write results/metrics.json, results/predictions.npz and the five "
            "figures next to this script"
        ),
    )
    return parser


def resolve_data_dir(value) -> Path:
    """Resolve ``--data-dir``; default to the ``mnist`` folder next to this file."""
    if value is None:
        return Path(__file__).resolve().parent / "mnist"
    return Path(value)


def _evaluate_all(data_dir, alpha: float, smoke: bool):
    """Train both models once and return the report plus the evaluated arrays."""
    X_train, y_train, X_test, y_test = load_mnist(data_dir)
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    if smoke:
        X_train = X_train[:SMOKE_TRAIN_SAMPLES]
        y_train = y_train[:SMOKE_TRAIN_SAMPLES]
        X_test = X_test[:SMOKE_TEST_SAMPLES]
        y_test = y_test[:SMOKE_TEST_SAMPLES]

    report = {
        "mode": "smoke" if smoke else "full",
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "alpha": float(alpha),
        "models": {},
    }
    predictions = {}
    model_classes = (
        ("naive_bayes", NaiveBayesClassifier),
        ("bayes_net", BayesNetClassifier),
    )
    for name, model_class in model_classes:
        model = model_class(alpha=alpha).fit(X_train, y_train)
        predictions[name] = model.predict(X_test)
        report["models"][name] = evaluate_predictions(y_test, predictions[name])

    bundle = {"images": X_test, "y_true": y_test, "predictions": predictions}
    return report, bundle


def run(data_dir, alpha: float, smoke: bool) -> dict:
    """Train both models on the same data and return the metrics report."""
    report, _ = _evaluate_all(data_dir, alpha, smoke)
    return report


def main(argv=None) -> int:
    """Parse arguments, run the evaluation and print one JSON object."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.save_results and args.smoke:
        parser.error("--save-results cannot be combined with --smoke")

    data_dir = resolve_data_dir(args.data_dir)
    if args.save_results:
        report, bundle = _evaluate_all(data_dir, args.alpha, args.smoke)
        report = save_artifacts(report, bundle)
    else:
        report = run(data_dir, args.alpha, args.smoke)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
