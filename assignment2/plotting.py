"""Figure generation for BME1322 Assignment 2.

Only drawing lives here: image arrays, matrices and labels are passed in by the
caller.  Importing the module selects the non-interactive Agg backend, builds
no figures, and never loads data or trains a model.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from bayes_net import FEATURE_NAMES, FEATURE_PARENTS, N_CLASSES

DPI = 150
_FEATURE_LABELS = tuple(
    f"F{index}\n{name}" for index, name in enumerate(FEATURE_NAMES)
)

# Node positions for the fixed structure: Y above a single row of features so
# the eight root edges stay uncrossed, and feature edges bow below the row.
_ROOT_POSITION = (0.0, 2.55)
_FEATURE_XS = (-5.6, -4.0, -2.4, -0.8, 0.8, 2.4, 4.0, 5.6)
_FEATURE_Y = 0.0


def plot_bayes_net_structure(path):
    """Draw the complete DAG declared by ``bayes_net``'s constants."""
    positions = {index: (x, _FEATURE_Y) for index, x in enumerate(_FEATURE_XS)}
    figure, axes = plt.subplots(figsize=(12.0, 6.4))

    for index in range(len(FEATURE_NAMES)):
        axes.annotate(
            "",
            xy=positions[index],
            xytext=_ROOT_POSITION,
            arrowprops=dict(
                arrowstyle="->",
                color="#94a3b8",
                linewidth=1.3,
                shrinkA=20,
                shrinkB=26,
            ),
        )

    for child, parents in enumerate(FEATURE_PARENTS):
        for parent in parents:
            axes.annotate(
                "",
                xy=positions[child],
                xytext=positions[parent],
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#c0392b",
                    linewidth=2.4,
                    shrinkA=26,
                    shrinkB=26,
                    connectionstyle="arc3,rad=0.45",
                ),
            )

    axes.text(
        *_ROOT_POSITION,
        "Y\n(digit 0-9)",
        ha="center",
        va="center",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fde68a", edgecolor="#92400e"),
    )
    for index, label in enumerate(_FEATURE_LABELS):
        axes.text(
            *positions[index],
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#e0f2fe", edgecolor="#0369a1"),
        )

    axes.set_title(
        "Small Bayesian network: Y root, eight features, edges F0->F1 and F1->F2",
        fontsize=11,
    )
    axes.set_xlim(-6.6, 6.6)
    axes.set_ylim(-1.15, 3.15)
    axes.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(matrix, model_label, path):
    """Draw a raw-count 10x10 confusion matrix (rows true, columns predicted)."""
    counts = np.asarray(matrix, dtype=np.int64)
    if counts.shape != (N_CLASSES, N_CLASSES):
        raise ValueError(f"expected a {N_CLASSES}x{N_CLASSES} matrix")

    figure, axes = plt.subplots(figsize=(6.8, 5.8))
    image = axes.imshow(counts, cmap="Blues")
    threshold = 0.55 * float(counts.max()) if counts.size else 0.0
    for row in range(N_CLASSES):
        for column in range(N_CLASSES):
            value = int(counts[row, column])
            if value == 0:
                continue
            axes.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > threshold else "#17202a",
            )

    axes.set_xticks(range(N_CLASSES))
    axes.set_yticks(range(N_CLASSES))
    axes.set_xlabel("Predicted label")
    axes.set_ylabel("True label")
    axes.set_title(f"{model_label} - confusion matrix (n={int(counts.sum())})")
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="count")
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)


def plot_error_examples(images, indices, true_labels, predicted_labels, model_label, path):
    """Draw the given misclassified images side by side with their labels."""
    pixels = np.asarray(images)
    index_array = np.asarray(indices, dtype=np.int64)
    true_array = np.asarray(true_labels, dtype=np.int64)
    predicted_array = np.asarray(predicted_labels, dtype=np.int64)

    if pixels.ndim != 2 or pixels.shape[1] != 784:
        raise ValueError("images must have shape (n, 784)")
    if index_array.shape[0] == 0:
        raise ValueError("no misclassified samples were supplied")
    if not (
        pixels.shape[0] == index_array.shape[0] == true_array.shape[0] == predicted_array.shape[0]
    ):
        raise ValueError("images, indices and labels must have the same length")

    count = index_array.shape[0]
    figure, axes = plt.subplots(1, count, figsize=(3.3 * count, 4.1), squeeze=False)
    for axis, image, index, true_label, predicted_label in zip(
        axes[0], pixels, index_array, true_array, predicted_array
    ):
        axis.imshow(
            np.asarray(image, dtype=np.uint8).reshape(28, 28),
            cmap="gray",
            vmin=0,
            vmax=255,
        )
        axis.set_title(
            f"sample_index {int(index)}\ntrue {int(true_label)} / pred {int(predicted_label)}",
            fontsize=10,
        )
        axis.axis("off")

    figure.suptitle(f"{model_label}: first misclassified test images", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)
