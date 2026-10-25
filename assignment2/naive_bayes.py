"""Bernoulli Naive Bayes classifier for BME1322 Assignment 2.

``NaiveBayesClassifier`` implements the course protocol v1: the grader passes
flattened ``(n_samples, 784)`` images whose pixels are raw values in
``[0, 255]``, and the model returns integer labels in ``0..9``.

Design fixed by ``.ai/PLAN.md`` (section 4):

* A pixel counts as "ink present" (1) only when its raw value is strictly
  greater than ``128``; every other pixel counts as 0.  Training and
  prediction use exactly the same rule.
* All ten classes ``[0, ..., 9]`` are always kept, even when a small training
  set does not contain every label.
* Class priors and the per-pixel Bernoulli likelihoods use add-``alpha``
  smoothing: ``P(c) = (N_c + alpha) / (N + 10 * alpha)`` and
  ``P(x_j = 1 | c) = (S_cj + alpha) / (N_c + 2 * alpha)``.
* Scores are accumulated in log space so that 784 factors cannot underflow.

The module depends only on the standard library and NumPy, and importing it
does not read data, train a model, or print anything.
"""

from __future__ import annotations

import math
import numbers

import numpy as np

N_FEATURES = 784
N_CLASSES = 10
BINARIZE_THRESHOLD = 128
_PREDICT_BATCH_SIZE = 2000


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
            f"X must be a 2-D array of shape (n_samples, {N_FEATURES}); "
            f"got {images.ndim} dimension(s)"
        )
    if images.shape[1] != N_FEATURES:
        raise ValueError(
            f"X must provide {N_FEATURES} features per sample; got {images.shape[1]}"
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
    if not (
        np.issubdtype(labels.dtype, np.number)
        and not np.issubdtype(labels.dtype, np.complexfloating)
    ):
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

    ``counts`` holds non-negative sample or ink counts.  Evaluating the sum in
    log space keeps the smoothing formulas usable for any finite positive
    ``alpha``: ``multiplier * alpha`` can never overflow, and zero counts give
    ``-inf`` through ``np.logaddexp`` instead of a divide-by-zero warning.
    """
    counts = np.asarray(counts, dtype=np.float64)
    log_counts = np.where(counts > 0.0, np.log(np.maximum(counts, 1.0)), -np.inf)
    return np.logaddexp(log_counts, math.log(multiplier) + math.log(alpha))


class NaiveBayesClassifier:
    """Bernoulli Naive Bayes classifier following the course protocol v1."""

    def __init__(self, alpha: float = 1.0):
        """Create an untrained classifier.

        Parameters
        ----------
        alpha:
            Additive smoothing coefficient.  Must be a finite positive real
            number; the default ``1.0`` corresponds to Laplace smoothing.
        """
        if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real):
            raise ValueError("alpha must be a finite positive real number")
        alpha_value = float(alpha)
        if not math.isfinite(alpha_value) or alpha_value <= 0.0:
            raise ValueError("alpha must be a finite positive real number")
        self.alpha = alpha_value
        self.classes_ = np.arange(N_CLASSES, dtype=np.int64)
        self.log_prior_ = None
        self.log_pixel_one_prob_ = None
        self.log_pixel_zero_prob_ = None

    def fit(self, X, y):
        """Estimate priors and Bernoulli likelihoods from raw pixel data.

        Parameters
        ----------
        X:
            ``(n_samples, 784)`` array of raw pixels in ``[0, 255]``; nested
            numeric sequences are accepted as well.
        y:
            ``(n_samples,)`` integer labels in ``0..9``.

        Returns
        -------
        NaiveBayesClassifier
            ``self``, so calls can be chained.
        """
        images = _validate_images(X)
        if images.shape[0] == 0:
            raise ValueError("training requires at least one sample")
        labels = _validate_labels(y, images.shape[0])

        alpha = self.alpha
        n_samples = float(images.shape[0])
        ink = images > BINARIZE_THRESHOLD

        class_counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
        ink_counts = np.zeros((N_CLASSES, N_FEATURES), dtype=np.float64)
        for label in range(N_CLASSES):
            mask = labels == label
            if np.any(mask):
                ink_counts[label] = ink[mask].sum(axis=0)

        # Same formulae as PLAN section 4.2, evaluated in log space:
        #   log P(c)            = log(N_c + alpha) - log(N + 10 * alpha)
        #   log P(x_j = 1 | c)  = log(S_cj + alpha) - log(N_c + 2 * alpha)
        #   log P(x_j = 0 | c)  = log(N_c - S_cj + alpha) - log(N_c + 2 * alpha)
        log_total = _log_scaled_sum(
            np.array([n_samples], dtype=np.float64), alpha, float(N_CLASSES)
        )
        self.log_prior_ = _log_scaled_sum(class_counts, alpha, 1.0) - log_total

        log_denominator = _log_scaled_sum(class_counts[:, None], alpha, 2.0)
        self.log_pixel_one_prob_ = (
            _log_scaled_sum(ink_counts, alpha, 1.0) - log_denominator
        )
        self.log_pixel_zero_prob_ = (
            _log_scaled_sum(class_counts[:, None] - ink_counts, alpha, 1.0)
            - log_denominator
        )
        return self

    def predict(self, X):
        """Predict labels for raw ``(n_samples, 784)`` images.

        The full Bernoulli score
        ``log P(c) + sum_j [x_j log p_cj + (1 - x_j) log (1 - p_cj)]`` is
        evaluated for every class; ties resolve to the smallest class index.

        Returns
        -------
        numpy.ndarray
            ``(n_samples,)`` int64 array with values in ``0..9``.
        """
        if self.log_pixel_one_prob_ is None:
            raise RuntimeError(
                "NaiveBayesClassifier.predict() requires a fitted model; "
                "call fit() first"
            )
        images = _validate_images(X)
        n_samples = images.shape[0]
        predictions = np.empty(n_samples, dtype=np.int64)
        one_log = self.log_pixel_one_prob_.T
        zero_log = self.log_pixel_zero_prob_.T
        for start in range(0, n_samples, _PREDICT_BATCH_SIZE):
            stop = min(start + _PREDICT_BATCH_SIZE, n_samples)
            ink = (images[start:stop] > BINARIZE_THRESHOLD).astype(np.float64)
            scores = self.log_prior_ + ink @ one_log + (1.0 - ink) @ zero_log
            predictions[start:stop] = np.argmax(scores, axis=1)
        return predictions
