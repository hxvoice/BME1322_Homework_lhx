"""Small hand-designed Bayesian network for BME1322 Assignment 2.

``BayesNetClassifier`` implements the course protocol v1 on top of eight
hand-designed discrete features.  The structure is fixed by ``.ai/PLAN.md``:

* ``Y`` (digit class 0-9) is the root and a parent of every feature node.
* Exactly two feature-to-feature edges exist: ``F0 -> F1`` and ``F1 -> F2``.
* Features ``F3``-``F7`` have ``Y`` as their only parent.

The joint distribution therefore factorises as

    P(y, F0..F7) = P(y) * P(F0|y) * P(F1|y,F0) * P(F2|y,F1)
                        * P(F3|y) * ... * P(F7|y).

Every conditional probability table uses add-``alpha`` smoothing and is stored
as log probabilities.  ``extract_features(X)`` maps raw ``(n, 784)`` images with
pixels in ``[0, 255]`` to an ``(n, 8)`` integer matrix whose columns take the
values 0-3.

The module depends only on the standard library and NumPy and has no import
side effects.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

N_PIXELS = 784
IMAGE_SIDE = 28
N_CLASSES = 10
N_DISCRETE_FEATURES = 8
FEATURE_STATES = 4
BINARIZE_THRESHOLD = 128

# Column order of ``extract_features`` output and node names used in reports.
FEATURE_NAMES = (
    "top_density",
    "middle_density",
    "bottom_density",
    "left_density",
    "center_density",
    "right_density",
    "aspect_ratio",
    "lr_asymmetry",
)

DENSITY_CUTS = (0.08, 0.18, 0.30)
ASPECT_RATIO_CUTS = (0.50, 0.80, 1.20)
ASYMMETRY_CUTS = (0.15, 0.35, 0.60)

# Three ascending cut points per feature; values land in 0-3 and a value equal
# to a cut point moves to the higher state (``np.digitize`` default).
FEATURE_CUTS = (DENSITY_CUTS,) * 6 + (ASPECT_RATIO_CUTS, ASYMMETRY_CUTS)

# Feature-to-feature parents only; ``Y`` is an additional parent of every
# feature.  Parents always have a smaller index than their child, so the graph
# is acyclic by construction.
FEATURE_PARENTS = ((), (0,), (1,), (), (), (), (), ())


def _validate_images(X) -> np.ndarray:
    """Return ``X`` as a validated float64 ``(n_samples, 784)`` array."""
    try:
        raw = np.asarray(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be convertible to a real-valued NumPy array") from exc
    if np.iscomplexobj(raw):
        raise ValueError(
            "X must contain real-valued pixels; complex input is not supported"
        )
    try:
        images = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be convertible to a real-valued NumPy array") from exc
    if images.ndim != 2:
        raise ValueError(
            f"X must be a 2-D array of shape (n_samples, {N_PIXELS}); "
            f"got {images.ndim} dimension(s)"
        )
    if images.shape[1] != N_PIXELS:
        raise ValueError(
            f"X must provide {N_PIXELS} features per sample; got {images.shape[1]}"
        )
    if not np.all(np.isfinite(images)):
        raise ValueError("X must not contain NaN or infinite pixel values")
    if images.size:
        low = float(images.min())
        high = float(images.max())
        if low < 0.0 or high > 255.0:
            raise ValueError(
                f"pixel values must lie within [0, 255]; got range [{low}, {high}]"
            )
    return images


def _validate_labels(y, n_samples: int) -> np.ndarray:
    """Return ``y`` as a validated int64 array of labels in ``0..9``."""
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError(f"y must be one-dimensional; got {labels.ndim} dimension(s)")
    if labels.shape[0] != n_samples:
        raise ValueError(f"y must contain {n_samples} labels; got {labels.shape[0]}")
    if np.iscomplexobj(labels):
        raise ValueError("y must contain integer class labels in 0..9")
    if not np.issubdtype(labels.dtype, np.number):
        raise ValueError("y must contain integer class labels in 0..9")
    values = labels.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("y must not contain NaN or infinite labels")
    if np.any(values != np.round(values)):
        raise ValueError("y must contain integer class labels in 0..9")
    if np.any(values < 0.0) or np.any(values > N_CLASSES - 1):
        raise ValueError(f"class labels must lie within [0, {N_CLASSES - 1}]")
    return values.astype(np.int64)


def _log_scaled_sum(counts, alpha: float, multiplier: float) -> np.ndarray:
    """Return ``log(counts + multiplier * alpha)`` without overflow or warnings.

    Counts are non-negative; the sum is evaluated in log space so that large
    ``alpha`` cannot overflow ``multiplier * alpha`` and zero counts yield
    ``-inf`` through ``np.logaddexp`` instead of a divide-by-zero warning.
    """
    counts = np.asarray(counts, dtype=np.float64)
    log_counts = np.where(counts > 0.0, np.log(np.maximum(counts, 1.0)), -np.inf)
    return np.logaddexp(log_counts, math.log(multiplier) + math.log(alpha))


def _aspect_ratios(ink: np.ndarray) -> np.ndarray:
    """Return width / height of the ink bounding box for each image.

    Both endpoints are included; blank images (no ink) get 0.
    """
    row_present = ink.any(axis=2)
    column_present = ink.any(axis=1)
    has_ink = row_present.any(axis=1)

    first_row = np.argmax(row_present, axis=1)
    last_row = IMAGE_SIDE - 1 - np.argmax(row_present[:, ::-1], axis=1)
    first_column = np.argmax(column_present, axis=1)
    last_column = IMAGE_SIDE - 1 - np.argmax(column_present[:, ::-1], axis=1)

    width = (last_column - first_column + 1).astype(np.float64)
    height = np.maximum((last_row - first_row + 1).astype(np.float64), 1.0)
    return np.where(has_ink, width / height, 0.0)


def _lr_asymmetries(ink: np.ndarray) -> np.ndarray:
    """Return the left/right XOR pixel count divided by the OR pixel count."""
    mirrored = ink[:, :, ::-1]
    differing = np.count_nonzero(ink != mirrored, axis=(1, 2)).astype(np.float64)
    union = np.count_nonzero(ink | mirrored, axis=(1, 2)).astype(np.float64)
    return np.divide(differing, union, out=np.zeros_like(differing), where=union > 0.0)


def extract_features(X):
    """Extract the eight discrete features from raw ``(n_samples, 784)`` images.

    Pixels strictly greater than ``128`` are ink.  The returned matrix has shape
    ``(n_samples, 8)`` and integer values 0-3 in every column; column order and
    cut points are the module-level constants ``FEATURE_NAMES`` and
    ``FEATURE_CUTS``.  The input array is never modified.
    """
    images = _validate_images(X)
    n_samples = images.shape[0]
    features = np.zeros((n_samples, N_DISCRETE_FEATURES), dtype=np.int64)
    if n_samples == 0:
        return features

    ink = (images > BINARIZE_THRESHOLD).reshape(n_samples, IMAGE_SIDE, IMAGE_SIDE)
    raw_values = np.empty((n_samples, N_DISCRETE_FEATURES), dtype=np.float64)

    # Region densities: numerator is ink pixels, denominator is every pixel of
    # the region (not the total ink count).
    raw_values[:, 0] = ink[:, 0:9, :].mean(axis=(1, 2))
    raw_values[:, 1] = ink[:, 9:19, :].mean(axis=(1, 2))
    raw_values[:, 2] = ink[:, 19:28, :].mean(axis=(1, 2))
    raw_values[:, 3] = ink[:, :, 0:9].mean(axis=(1, 2))
    raw_values[:, 4] = ink[:, :, 9:19].mean(axis=(1, 2))
    raw_values[:, 5] = ink[:, :, 19:28].mean(axis=(1, 2))
    raw_values[:, 6] = _aspect_ratios(ink)
    raw_values[:, 7] = _lr_asymmetries(ink)

    for column, cuts in enumerate(FEATURE_CUTS):
        features[:, column] = np.digitize(raw_values[:, column], cuts)
    return features


class BayesNetClassifier:
    """Bayesian network classifier with the fixed structure described above."""

    def __init__(self, alpha: float = 1.0):
        """Create an untrained classifier.

        Parameters
        ----------
        alpha:
            Additive smoothing coefficient for every CPT and the class prior.
            Must be a finite positive real number; the default ``1.0``
            corresponds to Laplace smoothing.
        """
        if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
            raise ValueError("alpha must be a finite positive real number")
        alpha_value = float(alpha)
        if not math.isfinite(alpha_value) or alpha_value <= 0.0:
            raise ValueError("alpha must be a finite positive real number")
        self.alpha = alpha_value
        self.classes_ = np.arange(N_CLASSES, dtype=np.int64)
        self.log_prior_ = None
        self.log_cpts_ = None

    def fit(self, X, y):
        """Learn the class prior and every CPT from raw pixel data.

        Parameters
        ----------
        X:
            ``(n_samples, 784)`` raw pixels in ``[0, 255]``; nested numeric
            sequences are accepted.
        y:
            ``(n_samples,)`` integer labels in ``0..9``.

        Returns
        -------
        BayesNetClassifier
            ``self``.

        Notes
        -----
        After fitting, ``log_prior_`` has shape ``(10,)`` and ``log_cpts_[i]``
        has shape ``(10, 4)`` for features whose only parent is ``Y`` and
        ``(10, 4, 4)`` for ``F1``/``F2``, with axes
        ``[class, feature-parent state, child state]``.
        """
        images = _validate_images(X)
        if images.shape[0] == 0:
            raise ValueError("training requires at least one sample")
        labels = _validate_labels(y, images.shape[0])
        features = extract_features(images)

        alpha = self.alpha
        n_samples = float(images.shape[0])
        class_counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
        log_total = float(
            _log_scaled_sum(np.array([n_samples]), alpha, float(N_CLASSES))[0]
        )
        self.log_prior_ = _log_scaled_sum(class_counts, alpha, 1.0) - log_total

        log_cpts = []
        for column, parents in enumerate(FEATURE_PARENTS):
            if parents:
                parent_states = features[:, parents[0]]
                flat = (
                    (labels * FEATURE_STATES + parent_states) * FEATURE_STATES
                    + features[:, column]
                )
                counts = np.bincount(
                    flat, minlength=N_CLASSES * FEATURE_STATES * FEATURE_STATES
                ).reshape(N_CLASSES, FEATURE_STATES, FEATURE_STATES)
            else:
                flat = labels * FEATURE_STATES + features[:, column]
                counts = np.bincount(
                    flat, minlength=N_CLASSES * FEATURE_STATES
                ).reshape(N_CLASSES, FEATURE_STATES)

            counts = counts.astype(np.float64)
            parent_totals = counts.sum(axis=-1, keepdims=True)
            log_cpts.append(
                _log_scaled_sum(counts, alpha, 1.0)
                - _log_scaled_sum(parent_totals, alpha, float(FEATURE_STATES))
            )

        self.log_cpts_ = tuple(log_cpts)
        return self

    def predict(self, X):
        """Predict digit labels for raw ``(n_samples, 784)`` images.

        Every feature is observed, so the score of class ``c`` is
        ``log P(c) + sum_i log P(F_i = f_i | parents_i)``; ties resolve to the
        smallest class index.

        Returns
        -------
        numpy.ndarray
            ``(n_samples,)`` int64 array with values in ``0..9``.
        """
        if self.log_cpts_ is None:
            raise RuntimeError(
                "BayesNetClassifier.predict() requires a fitted model; "
                "call fit() first"
            )
        features = extract_features(X)
        n_samples = features.shape[0]
        if n_samples == 0:
            return np.empty(0, dtype=np.int64)

        scores = np.repeat(self.log_prior_[None, :], n_samples, axis=0)
        for column, parents in enumerate(FEATURE_PARENTS):
            log_cpt = self.log_cpts_[column]
            if parents:
                scores = scores + log_cpt[
                    :, features[:, parents[0]], features[:, column]
                ].T
            else:
                scores = scores + log_cpt[:, features[:, column]].T
        return np.argmax(scores, axis=1).astype(np.int64)

