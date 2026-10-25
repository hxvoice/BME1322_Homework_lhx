"""Tests for the small Bayesian network classifier (Assignment 2, Phase 2).

Expected values are derived by hand from PLAN section 3-5: feature definitions,
cut points, DAG, and smoothed CPT formulae.  Feature extraction is stubbed only
where a test needs exact, countable feature combinations.
"""

import warnings

import numpy as np
import pytest

import bayes_net
from bayes_net import (
    FEATURE_NAMES,
    FEATURE_PARENTS,
    FEATURE_STATES,
    N_CLASSES,
    N_DISCRETE_FEATURES,
    N_PIXELS,
    BayesNetClassifier,
    extract_features,
)


def grid_image(grid):
    return np.asarray(grid, dtype=np.uint8).reshape(1, N_PIXELS)


def image_with_rectangle(height, width, top=0, left=0, value=255):
    grid = np.zeros((28, 28), dtype=np.uint8)
    grid[top:top + height, left:left + width] = value
    return grid_image(grid)


def half_image(top_half=True):
    grid = np.zeros((28, 28), dtype=np.uint8)
    rows = slice(0, 14) if top_half else slice(14, 28)
    grid[rows, :] = 255
    return grid_image(grid)


def side_image(left=True):
    grid = np.zeros((28, 28), dtype=np.uint8)
    columns = slice(0, 9) if left else slice(19, 28)
    grid[:, columns] = 255
    return grid_image(grid)


def joint_scores(model, features):
    """Recompute per-class joint log scores from learned parameters."""
    scores = np.repeat(model.log_prior_[None, :], features.shape[0], axis=0)
    for column, parents in enumerate(FEATURE_PARENTS):
        log_cpt = model.log_cpts_[column]
        if parents:
            scores = scores + log_cpt[
                :, features[:, parents[0]], features[:, column]
            ].T
        else:
            scores = scores + log_cpt[:, features[:, column]].T
    return scores


def stub_features(monkeypatch, features):
    """Replace module-level feature extraction with fixed feature rows."""
    table = np.asarray(features, dtype=np.int64)
    monkeypatch.setattr(bayes_net, "extract_features", lambda X: table)


def test_blank_and_solid_images_have_known_features():
    blank = np.zeros((1, N_PIXELS), dtype=np.uint8)
    solid = np.full((1, N_PIXELS), 255, dtype=np.uint8)

    features = extract_features(np.vstack([blank, solid]))

    assert features.shape == (2, N_DISCRETE_FEATURES)
    assert np.issubdtype(features.dtype, np.integer)
    assert features[0].tolist() == [0] * 8
    assert features[1].tolist() == [3, 3, 3, 3, 3, 3, 2, 0]


def test_binarization_boundary_is_strictly_greater_than_128():
    at_limit = np.zeros((28, 28), dtype=np.uint8)
    at_limit[0:9, :] = 128
    above_limit = np.zeros((28, 28), dtype=np.uint8)
    above_limit[0:9, :] = 129

    features = extract_features(
        np.vstack([grid_image(at_limit), grid_image(above_limit)])
    )

    assert features[0].tolist() == [0] * 8  # 128 is still background
    assert features[1, 0] == 3  # 129 counts as ink: full top region
    assert features[1, 3] == 3  # left region: 9 of 28 columns


def test_region_features_use_the_documented_slices():
    grid = np.zeros((28, 28), dtype=np.uint8)
    grid[9:19, 9:19] = 255  # only the middle-centre block

    features = extract_features(grid_image(grid))

    # top/middle/bottom then left/centre/right, then aspect ratio and asymmetry
    assert features[0].tolist() == [0, 3, 0, 0, 3, 0, 2, 0]


@pytest.mark.parametrize(
    "height, width, expected",
    [
        (10, 8, 2),  # 8/10 = 0.80 hits a cut point -> higher state
        (10, 5, 1),  # 5/10 = 0.50 hits a cut point -> higher state
        (10, 12, 3),  # 12/10 = 1.20 hits the last cut point
        (28, 4, 0),  # 4/28 is below the first cut point
        (20, 10, 1),
    ],
)
def test_aspect_ratio_includes_both_bounding_box_endpoints(height, width, expected):
    features = extract_features(image_with_rectangle(height, width, top=4, left=3))
    assert features[0, 6] == expected


def test_lr_asymmetry_uses_xor_over_union():
    left_column = np.zeros((28, 28), dtype=np.uint8)
    left_column[:, 0] = 255  # mirror image lands in column 27: XOR = OR

    symmetric_block = np.zeros((28, 28), dtype=np.uint8)
    symmetric_block[10:18, 12:16] = 255  # centres on the vertical axis

    features = extract_features(
        np.vstack([grid_image(left_column), grid_image(symmetric_block)])
    )

    assert features[0, 7] == 3  # ratio 1.0
    assert features[1, 7] == 0  # ratio 0.0


def test_extract_features_accepts_lists_and_equal_valued_floats():
    image = image_with_rectangle(6, 6, top=2, left=2)
    expected = extract_features(image)

    as_floats = extract_features(image.astype(np.float64))
    as_lists = extract_features(image.tolist())

    assert np.array_equal(expected, as_floats)
    assert np.array_equal(expected, as_lists)
    assert np.array_equal(expected, extract_features(image))  # input unchanged
    assert image.dtype == np.uint8

    empty = extract_features(np.empty((0, N_PIXELS)))
    assert empty.shape == (0, N_DISCRETE_FEATURES)
    assert np.issubdtype(empty.dtype, np.integer)


def test_structure_constants_match_the_plan():
    assert N_DISCRETE_FEATURES == 8
    assert len(FEATURE_NAMES) == 8
    assert FEATURE_NAMES[0] == "top_density"
    assert FEATURE_NAMES[6] == "aspect_ratio"
    assert FEATURE_STATES == 4

    # Y plus at most one feature parent, only the two planned feature edges.
    assert FEATURE_PARENTS == ((), (0,), (1,), (), (), (), (), ())
    edges = [
        (parent, child)
        for child, parents in enumerate(FEATURE_PARENTS)
        for parent in parents
    ]
    assert edges == [(0, 1), (1, 2)]
    for child, parents in enumerate(FEATURE_PARENTS):
        assert len(parents) + 1 <= 2
        assert all(parent < child for parent in parents)  # acyclic


def test_learned_parameter_shapes(monkeypatch):
    stub_features(monkeypatch, np.zeros((3, N_DISCRETE_FEATURES), dtype=np.int64))
    model = BayesNetClassifier().fit(
        np.zeros((3, N_PIXELS), dtype=np.uint8), np.array([0, 1, 2])
    )

    assert model.log_prior_.shape == (N_CLASSES,)
    assert [cpt.shape for cpt in model.log_cpts_] == [
        (N_CLASSES, FEATURE_STATES),
        (N_CLASSES, FEATURE_STATES, FEATURE_STATES),
        (N_CLASSES, FEATURE_STATES, FEATURE_STATES),
        (N_CLASSES, FEATURE_STATES),
        (N_CLASSES, FEATURE_STATES),
        (N_CLASSES, FEATURE_STATES),
        (N_CLASSES, FEATURE_STATES),
        (N_CLASSES, FEATURE_STATES),
    ]


def test_cpt_estimation_uses_smoothed_counts(monkeypatch):
    features = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 3, 2, 2, 2, 1, 1],
        ]
    )
    stub_features(monkeypatch, features)

    model = BayesNetClassifier().fit(
        np.zeros((3, N_PIXELS), dtype=np.uint8), np.array([0, 0, 1])
    )

    prior = np.exp(model.log_prior_)
    assert prior[0] == pytest.approx(3 / 13)  # (2 + 1) / (3 + 10)
    assert prior[1] == pytest.approx(2 / 13)  # (1 + 1) / (3 + 10)
    assert prior[2] == pytest.approx(1 / 13)  # (0 + 1) / (3 + 10)

    # F0 has only Y as parent: [class, child state].
    top_density = np.exp(model.log_cpts_[0])
    assert top_density[0, 0] == pytest.approx(3 / 6)  # (2 + 1) / (2 + 4)
    assert top_density[0, 1] == pytest.approx(1 / 6)  # (0 + 1) / (2 + 4)
    assert top_density[1, 1] == pytest.approx(2 / 5)  # (1 + 1) / (1 + 4)
    assert top_density[1, 0] == pytest.approx(1 / 5)  # (0 + 1) / (1 + 4)

    # F1 has parents (Y, F0): P(F1 = v | Y = 0, F0 = 0) = (2 + 1) / (2 + 4).
    middle_density = np.exp(model.log_cpts_[1])
    assert middle_density[0, 0, 0] == pytest.approx(3 / 6)
    assert middle_density[0, 0, 1] == pytest.approx(1 / 6)
    assert middle_density[1, 1, 1] == pytest.approx(2 / 5)
    # Unobserved parent configuration (Y = 1, F0 = 0) stays uniform.
    assert np.allclose(middle_density[1, 0, :], 0.25)

    for log_cpt in model.log_cpts_:
        assert np.allclose(np.exp(log_cpt).sum(axis=-1), 1.0)


def test_non_default_alpha_changes_prior_and_cpt(monkeypatch):
    features = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 3, 2, 2, 2, 1, 1],
        ]
    )
    stub_features(monkeypatch, features)

    model = BayesNetClassifier(alpha=0.5).fit(
        np.zeros((3, N_PIXELS), dtype=np.uint8), np.array([0, 0, 1])
    )

    assert model.alpha == 0.5
    assert np.exp(model.log_prior_)[0] == pytest.approx(2.5 / 8)  # (2+0.5)/(3+5)
    assert np.exp(model.log_cpts_[0])[0, 0] == pytest.approx(2.5 / 4)  # (2+0.5)/(2+2)
    assert np.exp(model.log_cpts_[1])[1, 1, 1] == pytest.approx(1.5 / 3)  # (1+0.5)/(1+2)


def test_double_parent_cpt_drives_the_prediction(monkeypatch):
    # Class 0: F1 equals F0.  Class 1: F1 is the opposite of F0.
    zeros = [0, 0, 0, 0, 0, 0, 0, 0]
    ones = [1, 1, 0, 0, 0, 0, 0, 0]
    flipped = [0, 1, 0, 0, 0, 0, 0, 0]
    opposite = [1, 0, 0, 0, 0, 0, 0, 0]
    training = np.array([zeros] * 4 + [ones] * 4 + [flipped] * 4 + [opposite] * 4)
    labels = np.array([0] * 8 + [1] * 8)
    stub_features(monkeypatch, training)

    model = BayesNetClassifier().fit(np.zeros((16, N_PIXELS), dtype=np.uint8), labels)

    query = np.array([flipped])
    stub_features(monkeypatch, query)
    prediction = model.predict(np.zeros((1, N_PIXELS), dtype=np.uint8))

    # P(F1 = 1 | Y = 1, F0 = 0) = 5/8 but P(F1 = 1 | Y = 0, F0 = 0) = 1/8, so
    # the parent-aware joint score favours class 1 by log 5.  Dropping the F0
    # parent would leave both marginals at 4/8 (a tie resolved to class 0).
    assert prediction.tolist() == [1]
    scores = joint_scores(model, query)
    assert scores[0, 1] - scores[0, 0] == pytest.approx(np.log(5.0))


def test_fit_and_predict_on_synthetic_images():
    X = np.vstack([half_image(True), half_image(False)])
    y = np.array([3, 8])

    model = BayesNetClassifier().fit(X, y)

    # The top-half image differs from the bottom-half model in F0/F1/F2 only,
    # and the F0 -> F1 edge reinforces the matching class.
    assert model.predict(X).tolist() == [3, 8]


def test_fit_returns_self_and_prediction_contract():
    X = np.vstack([half_image(True), half_image(False)])
    y = np.array([3, 8])
    model = BayesNetClassifier()

    assert model.fit(X, y) is model
    prediction = model.predict(X)
    assert prediction.shape == (2,)
    assert np.issubdtype(prediction.dtype, np.integer)
    assert set(prediction.tolist()) <= set(range(N_CLASSES))

    empty = model.predict(np.empty((0, N_PIXELS)))
    assert empty.shape == (0,)
    assert np.issubdtype(empty.dtype, np.integer)


def test_predict_before_fit_raises_runtime_error():
    model = BayesNetClassifier()
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((1, N_PIXELS), dtype=np.uint8))


def test_refit_matches_fresh_instance():
    first_X = np.vstack([half_image(True), half_image(False)])
    first_y = np.array([3, 8])
    second_X = np.vstack([side_image(True), side_image(False)])
    second_y = np.array([0, 7])

    refitted = BayesNetClassifier().fit(first_X, first_y).fit(second_X, second_y)
    fresh = BayesNetClassifier().fit(second_X, second_y)

    assert np.allclose(refitted.log_prior_, fresh.log_prior_)
    for refitted_cpt, fresh_cpt in zip(refitted.log_cpts_, fresh.log_cpts_):
        assert np.allclose(refitted_cpt, fresh_cpt)
    assert np.array_equal(refitted.predict(second_X), fresh.predict(second_X))


def test_ties_resolve_to_the_smallest_class(monkeypatch):
    stub_features(monkeypatch, np.zeros((2, N_DISCRETE_FEATURES), dtype=np.int64))
    model = BayesNetClassifier().fit(
        np.zeros((2, N_PIXELS), dtype=np.uint8), np.array([0, 1])
    )

    stub_features(monkeypatch, np.zeros((1, N_DISCRETE_FEATURES), dtype=np.int64))
    prediction = model.predict(np.zeros((1, N_PIXELS), dtype=np.uint8))
    assert prediction.tolist() == [0]


def test_extreme_alpha_keeps_parameters_and_scores_finite():
    X = np.vstack([side_image(True), side_image(False)])
    y = np.array([0, 7])
    features = extract_features(X)

    for alpha in (1e-20, 1e308):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            model = BayesNetClassifier(alpha=alpha).fit(X, y)
            prediction = model.predict(X)

        assert np.all(np.isfinite(model.log_prior_))
        for log_cpt in model.log_cpts_:
            assert np.all(np.isfinite(log_cpt))
        assert np.all(np.isfinite(joint_scores(model, features)))
        assert np.all((prediction >= 0) & (prediction <= N_CLASSES - 1))


@pytest.mark.parametrize(
    "alpha", [0.0, -1.0, float("nan"), float("inf"), float("-inf"), "1.0", None, True]
)
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        BayesNetClassifier(alpha=alpha)


@pytest.mark.parametrize(
    "X",
    [
        np.zeros(N_PIXELS),
        np.zeros((2, N_PIXELS - 1)),
        np.full((1, N_PIXELS), np.nan),
        np.full((1, N_PIXELS), np.inf),
        np.full((1, N_PIXELS), -1.0),
        np.full((1, N_PIXELS), 256.0),
        np.empty((0, N_PIXELS)),
    ],
)
def test_invalid_X_rejected_during_fit(X):
    y = np.zeros(X.shape[0], dtype=np.int64)
    with pytest.raises(ValueError):
        BayesNetClassifier().fit(X, y)


@pytest.mark.parametrize(
    "y",
    [
        np.array([0, 1, 2]),
        np.array([0]),
        np.array([[0], [1]]),
        np.array([0, 10]),
        np.array([0, -1]),
        np.array([0.0, 1.5]),
    ],
)
def test_invalid_y_rejected_during_fit(y):
    X = np.vstack([half_image(True), half_image(False)])
    with pytest.raises(ValueError):
        BayesNetClassifier().fit(X, y)


def test_complex_and_malformed_inputs_rejected():
    X = np.vstack([half_image(True), half_image(False)])
    y = np.array([0, 1])
    complex_X = X.astype(np.complex128) + 1j

    with pytest.raises(ValueError):
        BayesNetClassifier().fit(complex_X, y)

    model = BayesNetClassifier().fit(X, y)
    with pytest.raises(ValueError):
        model.predict(complex_X)
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, N_PIXELS - 1)))
    with pytest.raises(ValueError):
        extract_features(np.zeros((1, N_PIXELS - 1)))


