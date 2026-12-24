"""Tests for shared traffic evaluation metrics."""

import numpy as np

from sr_traffic.utils.metrics import rank_errors, relative_tts_error, total_travel_time


def test_relative_tts_error_integrates_density_over_space_and_time():
    time = np.array([0.0, 2.0])
    position = np.array([0.0, 1.0])
    true_density = 2.0 * np.ones((2, 2))
    model_density = 3.0 * np.ones((2, 2))

    assert total_travel_time(true_density, time, position) == 4.0
    assert total_travel_time(model_density, time, position) == 6.0
    assert relative_tts_error(true_density, model_density, time, position) == 0.5


def test_failed_predictions_do_not_affect_finite_ranks():
    ranks = rank_errors([[3.0, 0.1], [1.0, np.nan], [2.0, 0.2]])
    np.testing.assert_equal(ranks, [[3, 1], [1, np.nan], [2, 2]])
