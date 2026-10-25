"""Tests for the Bernoulli Naive Bayes classifier (Assignment 2, Phase 1).

Every expected value is derived by hand from the formulas fixed in
``.ai/PLAN.md`` section 4; the tests never re-run the model's own scoring code
to build expectations and never use a ready-made classifier as an oracle.
"""

import warnings

import numpy as np
import pytest

from naive_bayes import BINARIZE_THRESHOLD, N_FEATURES, NaiveBayesClassifier


def blank_image(pixels=(), value=255, dtype=np.uint8):
    """Return one 784-pixel image with ``value`` at ``pixels``, 0 elsewhere."""
    image = np.zeros(N_FEATURES, dtype=dtype)
    image[list(pixels)] = value
    return image


def stack(*images):
    """Stack 784-pixel images into an ``(n, 784)`` matrix."""
    return np.vstack(images)


def class_scores(model, images):
    """Recompute per-class log scores from learned parameters (finiteness only)."""
    binary = (np.asarray(images, dtype=np.float64) > BINARIZE_THRESHOLD).astype(
        np.float64
    )
    return (
        model.log_prior_
        + binary @ model.log_pixel_one_prob_.T
        + (1.0 - binary) @ model.log_pixel_zero_prob_.T
    )


def test_alpha_one_prior_and_likelihoods():
    # 3 samples: two of class 0 (ink at pixel 0) and one of class 1 (ink at 1).
    X = stack(blank_image([0]), blank_image([0]), blank_image([1]))
    y = np.array([0, 0, 1])

    model = NaiveBayesClassifier().fit(X, y)

    assert model.alpha == 1.0
    assert model.classes_.tolist() == list(range(10))
    assert np.exp(model.log_prior_[0]) == pytest.approx(3 / 13)  # (2 + 1) / (3 + 10)
    assert np.exp(model.log_prior_[1]) == pytest.approx(2 / 13)  # (1 + 1) / (3 + 10)
    assert np.exp(model.log_prior_[2]) == pytest.approx(1 / 13)  # (0 + 1) / (3 + 10)

    one_prob = np.exp(model.log_pixel_one_prob_)
    assert one_prob[0, 0] == pytest.approx(3 / 4)  # (2 + 1) / (2 + 2)
    assert one_prob[0, 1] == pytest.approx(1 / 4)  # (0 + 1) / (2 + 2)
    assert one_prob[1, 0] == pytest.approx(1 / 3)  # (0 + 1) / (1 + 2)
    assert one_prob[1, 1] == pytest.approx(2 / 3)  # (1 + 1) / (1 + 2)
    assert np.exp(model.log_pixel_zero_prob_)[0, 0] == pytest.approx(1 / 4)


def test_alpha_half_participates_in_estimation():
    X = stack(blank_image([0]), blank_image([0]), blank_image([1]))
    y = np.array([0, 0, 1])

    model = NaiveBayesClassifier(alpha=0.5).fit(X, y)

    assert model.alpha == 0.5
    assert np.exp(model.log_prior_[0]) == pytest.approx(2.5 / 8)  # (2 + 0.5) / (3 + 5)
    assert np.exp(model.log_prior_[1]) == pytest.approx(1.5 / 8)  # (1 + 0.5) / (3 + 5)

    one_prob = np.exp(model.log_pixel_one_prob_)
    assert one_prob[0, 0] == pytest.approx(2.5 / 3)  # (2 + 0.5) / (2 + 1)
    assert one_prob[1, 0] == pytest.approx(0.5 / 2)  # (0 + 0.5) / (1 + 1)


def test_prediction_matches_hand_computed_class():
    ink = blank_image([100])
    background = blank_image([])
    X = stack(ink, ink, background, background)
    y = np.array([3, 3, 7, 7])

    model = NaiveBayesClassifier().fit(X, y)
    prediction = model.predict(ink.reshape(1, -1))

    # Priors are equal and the 783 untouched pixels behave identically, so the
    # decision reduces to pixel 100: p(1 | 3) = 3/4 versus p(1 | 7) = 1/4.
    # Class 3 therefore wins by log(3/4) - log(1/4) = log 3 > 0.
    assert prediction.tolist() == [3]

    # Same argument for the background pixel: p(1 | 7) = 1/4 < p(1 | 3) = 3/4.
    assert model.predict(background.reshape(1, -1)).tolist() == [7]


def test_scores_include_zero_pixel_terms():
    dense = blank_image(range(400))
    sparse = blank_image([0])
    X = stack(dense, dense, sparse, sparse)
    y = np.array([0, 0, 1, 1])

    model = NaiveBayesClassifier().fit(X, y)
    prediction = model.predict(np.zeros((1, N_FEATURES), dtype=np.uint8))

    # For an all-zero query, class 1 assigns probability 3/4 to each background
    # pixel, while class 0 assigns 1/4 to pixels 0..399 and 3/4 elsewhere.
    # Class 1 must win; omitting the (1 - x) * log(1 - p) terms would leave both
    # scores equal to their priors and return class 0 instead.
    assert prediction.tolist() == [1]


def test_binarization_threshold_and_input_types():
    at_threshold = blank_image([0], value=int(BINARIZE_THRESHOLD))
    above_threshold = blank_image([0], value=int(BINARIZE_THRESHOLD) + 1)
    X = stack(at_threshold, at_threshold, above_threshold, above_threshold)
    y = np.array([0, 0, 1, 1])

    model = NaiveBayesClassifier().fit(X, y)
    one_prob = np.exp(model.log_pixel_one_prob_)
    assert one_prob[0, 0] == pytest.approx(1 / 4)  # 128 is background: (0 + 1) / (2 + 2)
    assert one_prob[1, 0] == pytest.approx(3 / 4)  # 129 is ink:        (2 + 1) / (2 + 2)

    probe = np.zeros((2, N_FEATURES), dtype=np.float64)
    probe[0, 0] = float(BINARIZE_THRESHOLD)
    probe[1, 0] = float(BINARIZE_THRESHOLD) + 1.0
    assert model.predict(probe).tolist() == [0, 1]

    # uint8 input, equal-valued float input and plain nested lists agree.
    assert np.array_equal(model.predict(X), model.predict(X.astype(np.float64)))
    assert np.array_equal(model.predict(X), model.predict(X.tolist()))
    assert model.predict(X.tolist()).tolist() == [0, 0, 1, 1]


def test_smoothing_keeps_degenerate_data_finite():
    black = np.zeros((1, N_FEATURES), dtype=np.uint8)
    white = np.full((1, N_FEATURES), 255, dtype=np.uint8)
    X = stack(black, white, white)
    y = np.array([2, 5, 5])  # classes 2 and 5 only; 8 classes never observed

    model = NaiveBayesClassifier().fit(X, y)
    one_prob = np.exp(model.log_pixel_one_prob_)

    assert np.all(np.isfinite(model.log_prior_))
    assert np.all(np.isfinite(model.log_pixel_one_prob_))
    assert np.all(np.isfinite(model.log_pixel_zero_prob_))
    assert np.all(one_prob > 0.0) and np.all(one_prob < 1.0)

    assert one_prob[2, 0] == pytest.approx(1 / 3)  # class 2:      (0 + 1) / (1 + 2)
    assert one_prob[5, 0] == pytest.approx(3 / 4)  # class 5:      (2 + 1) / (2 + 2)
    assert one_prob[9, 0] == pytest.approx(1 / 2)  # unseen class: (0 + 1) / (0 + 2)

    prediction = model.predict(black)
    assert prediction.shape == (1,)
    assert 0 <= int(prediction[0]) <= 9


def test_fit_returns_self_and_prediction_contract():
    X = stack(blank_image([0]), blank_image([1]), blank_image([]))
    y = np.array([4, 5, 6])
    model = NaiveBayesClassifier()

    assert model.fit(X, y) is model

    prediction = model.predict(X)
    assert prediction.shape == (3,)
    assert np.issubdtype(prediction.dtype, np.integer)
    assert set(prediction.tolist()) <= set(range(10))

    empty = model.predict(np.empty((0, N_FEATURES)))
    assert empty.shape == (0,)
    assert np.issubdtype(empty.dtype, np.integer)


def test_predict_before_fit_raises_runtime_error():
    model = NaiveBayesClassifier()
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((1, N_FEATURES), dtype=np.uint8))


def test_refit_matches_fresh_instance():
    first_X = stack(blank_image([0]), blank_image([1]))
    first_y = np.array([0, 1])
    second_X = stack(blank_image([2]), blank_image([2]), blank_image([3]))
    second_y = np.array([7, 7, 8])

    refitted = NaiveBayesClassifier().fit(first_X, first_y).fit(second_X, second_y)
    fresh = NaiveBayesClassifier().fit(second_X, second_y)

    assert np.allclose(refitted.log_prior_, fresh.log_prior_)
    assert np.allclose(refitted.log_pixel_one_prob_, fresh.log_pixel_one_prob_)
    assert np.array_equal(refitted.predict(second_X), fresh.predict(second_X))


def test_ties_resolve_to_smallest_class_index():
    image = blank_image([0, 1, 2])
    # Two samples with the identical pattern but different labels give equal
    # priors and equal likelihoods, so classes 0 and 1 tie exactly.
    model = NaiveBayesClassifier().fit(stack(image, image), np.array([0, 1]))
    assert model.predict(image.reshape(1, -1)).tolist() == [0]


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        NaiveBayesClassifier(alpha=alpha)


@pytest.mark.parametrize("alpha", ["1.0", None, True])
def test_non_real_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        NaiveBayesClassifier(alpha=alpha)


@pytest.mark.parametrize(
    "X",
    [
        np.zeros(N_FEATURES),  # one-dimensional input
        np.zeros((2, N_FEATURES - 1)),  # wrong feature count
        np.full((1, N_FEATURES), np.nan),  # NaN pixels
        np.full((1, N_FEATURES), np.inf),  # infinite pixels
        np.full((1, N_FEATURES), -1.0),  # below the valid pixel range
        np.full((1, N_FEATURES), 256.0),  # above the valid pixel range
        np.empty((0, N_FEATURES)),  # empty training set
    ],
)
def test_invalid_X_rejected_during_fit(X):
    y = np.zeros(X.shape[0], dtype=np.int64)
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit(X, y)


@pytest.mark.parametrize(
    "y",
    [
        np.array([0, 1, 2]),  # more labels than samples
        np.array([0]),  # fewer labels than samples
        np.array([[0], [1]]),  # two-dimensional labels
        np.array([0, 10]),  # label above the class range
        np.array([0, -1]),  # negative label
        np.array([0.0, 1.5]),  # non-integer label
    ],
)
def test_invalid_y_rejected_during_fit(y):
    X = stack(blank_image([0]), blank_image([1]))
    with pytest.raises(ValueError):
        NaiveBayesClassifier().fit(X, y)


def test_predict_validates_its_input():
    model = NaiveBayesClassifier().fit(
        stack(blank_image([0]), blank_image([1])), np.array([0, 1])
    )
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, N_FEATURES - 1)))
    with pytest.raises(ValueError):
        model.predict(np.full((1, N_FEATURES), 300.0))


def test_tiny_alpha_regression_stays_finite_and_predicts_expected_class():
    # REVIEW B1 reproduction: two complementary halves plus a query that keeps
    # the class-7 half and adds ink at pixel 0.
    left = blank_image(range(392))
    right = blank_image(range(392, N_FEATURES))
    query = right.copy()
    query[0] = 255

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model = NaiveBayesClassifier(alpha=1e-20).fit(
            stack(left, right), np.array([0, 7])
        )
        prediction = model.predict(query.reshape(1, -1))

    # Class 7 matches 392 inked and 391 background pixels of the query, while
    # class 0 is penalised on both halves, so class 7 must win.
    assert prediction.tolist() == [7]
    assert np.all(np.isfinite(model.log_prior_))
    assert np.all(np.isfinite(model.log_pixel_one_prob_))
    assert np.all(np.isfinite(model.log_pixel_zero_prob_))
    assert np.all(np.isfinite(class_scores(model, query.reshape(1, -1))))


def test_huge_alpha_regression_stays_finite():
    X = stack(blank_image([0]), blank_image([1]))
    y = np.array([0, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model = NaiveBayesClassifier(alpha=1e308).fit(X, y)
        prediction = model.predict(X)

    assert np.all(np.isfinite(model.log_prior_))
    assert np.all(np.isfinite(model.log_pixel_one_prob_))
    assert np.all(np.isfinite(model.log_pixel_zero_prob_))
    assert np.all(np.isfinite(class_scores(model, X)))
    assert np.all((prediction >= 0) & (prediction <= 9))


def test_complex_images_rejected_without_casting_warning():
    X = stack(blank_image([0]), blank_image([1]))
    y = np.array([0, 1])
    complex_X = X.astype(np.complex128) + 1j

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            NaiveBayesClassifier().fit(complex_X, y)

        model = NaiveBayesClassifier().fit(X, y)
        with pytest.raises(ValueError):
            model.predict(complex_X)



