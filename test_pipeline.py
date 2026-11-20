"""Unit tests for data transformations, forecast horizons, and QP weights."""

import unittest
from importlib import import_module

import numpy as np
import pandas as pd

from execute_series import SCENARIOS, load_scenario_data, validate_monthly_sample
from forecast_combination import (
    build_ar_matrix,
    build_direct_ar_matrix,
    estimate_optimal_weights,
    giacomini_white_test,
    run_recursive_forecasts,
    solve_simplex_qp,
)


importer = import_module("prepare_data")


class MedeirosDataTests(unittest.TestCase):
    def test_dates_and_complete_monthly_sample(self):
        config = SCENARIOS["resultados_medeiros"]
        data = load_scenario_data(config)
        self.assertEqual(len(data.columns), 122)
        self.assertEqual(len(data), 671)
        for column in data:
            validate_monthly_sample(data[column].dropna(), config["start"], config["end"])
        self.assertTrue(np.isfinite(data.to_numpy()).all())


class TransformationTests(unittest.TestCase):
    def setUp(self):
        self.series = pd.Series([1.0, 2.0, 4.0, 8.0])

    def test_ufrgs_transformation_codes(self):
        np.testing.assert_allclose(
            importer.apply_transformation(self.series, 1), self.series
        )
        np.testing.assert_allclose(
            importer.apply_transformation(self.series, 2).dropna(), [1.0, 2.0, 4.0]
        )
        np.testing.assert_allclose(
            importer.apply_transformation(self.series, 3).dropna(), [1.0, 2.0]
        )
        np.testing.assert_allclose(
            importer.apply_transformation(self.series, 4), np.log(self.series)
        )
        np.testing.assert_allclose(
            importer.apply_transformation(self.series, 5).dropna(),
            np.log([2.0, 2.0, 2.0]),
        )
        np.testing.assert_allclose(
            importer.apply_transformation(self.series, 6).dropna(),
            [0.0, 0.0],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            importer.apply_transformation(self.series, 7).dropna(), [1.0, 1.0, 1.0]
        )


class ForecastSequenceTests(unittest.TestCase):
    def test_h1_direct_matrix_matches_original_ar_design(self):
        y = np.arange(1.0, 9.0)
        y_ar, x_ar = build_ar_matrix(y, n_reg=3)
        y_direct, x_direct = build_direct_ar_matrix(y, n_reg=3, horizon=1)
        np.testing.assert_allclose(y_ar, y_direct)
        np.testing.assert_allclose(x_ar, x_direct)

    def test_direct_h3_matrix_uses_origin_information_only(self):
        y = np.arange(1.0, 10.0)
        targets, regressors = build_direct_ar_matrix(y, n_reg=3, horizon=3)
        np.testing.assert_allclose(targets, [6.0, 7.0, 8.0, 9.0])
        np.testing.assert_allclose(
            regressors,
            [[1.0, 3.0, 2.0, 1.0],
             [1.0, 4.0, 3.0, 2.0],
             [1.0, 5.0, 4.0, 3.0],
             [1.0, 6.0, 5.0, 4.0]],
        )

    def test_p_is_sequence_length_and_T_is_fixed(self):
        rng = np.random.default_rng(123)
        y = np.zeros(46)
        for index in range(1, len(y)):
            y[index] = 0.4 * y[index - 1] + rng.normal(scale=0.5)

        forecasts, metrics, weights, _ = run_recursive_forecasts(
            y, n_reg=4, k=2, T_initial=36, P=10
        )
        self.assertEqual(len(forecasts), 10)
        self.assertEqual(metrics["T_base_effective"], 32)
        self.assertEqual(metrics["P_forecasts"], 10)
        self.assertAlmostEqual(metrics["lambda_hat"], 10 / 32)
        self.assertEqual(len(weights), 10)
        for weight in weights:
            self.assertAlmostEqual(float(np.sum(weight)), 1.0, places=10)
            self.assertGreaterEqual(float(np.min(weight)), -1e-12)

    def test_direct_h3_forecast_indices_and_effective_T(self):
        rng = np.random.default_rng(456)
        y = rng.normal(size=46)
        dates = pd.date_range("2000-01-01", periods=len(y), freq="MS")
        forecasts, metrics, _, _ = run_recursive_forecasts(
            y, dates=dates, n_reg=4, k=2, T_initial=36, P=8, horizon=3
        )
        self.assertEqual(metrics["horizon"], 3)
        self.assertEqual(metrics["T_base_effective"], 30)
        self.assertEqual(metrics["P_forecasts"], 8)
        self.assertEqual(int(forecasts.iloc[0]["origin_index"]), 35)
        self.assertEqual(int(forecasts.iloc[0]["time_index"]), 38)
        self.assertEqual(pd.Timestamp(forecasts.iloc[0]["origin_date"]), dates[35])
        self.assertEqual(pd.Timestamp(forecasts.iloc[0]["date"]), dates[38])

    def test_multistep_weights_use_hac_by_default(self):
        rng = np.random.default_rng(789)
        y = np.cumsum(rng.normal(size=50))
        res_h1 = estimate_optimal_weights(y, n_reg=4, k=2, T_base=30, P=5, horizon=1)
        self.assertEqual(res_h1["hac_lags"], 0)

        res_h3 = estimate_optimal_weights(y, n_reg=4, k=2, T_base=30, P=5, horizon=3)
        self.assertEqual(res_h3["hac_lags"], 2)

        res_h3_white = estimate_optimal_weights(
            y, n_reg=4, k=2, T_base=30, P=5, horizon=3, hac_lags=0
        )
        self.assertEqual(res_h3_white["hac_lags"], 0)
        # For persistent series, HAC variance is larger than White
        self.assertGreater(np.trace(res_h3["A_hat"]), np.trace(res_h3_white["A_hat"]))

    def test_qp_solution_respects_simplex(self):
        omega = np.array([[2.0, 0.2], [0.2, 1.0]])
        weights, info = solve_simplex_qp(omega, return_info=True)
        self.assertTrue(info["converged"])
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=12)
        self.assertGreaterEqual(float(np.min(weights)), 0.0)


class GiacominiWhiteTests(unittest.TestCase):
    def test_h1_matches_intercept_only_ols_statistic(self):
        actual = np.zeros(5)
        forecast_1 = np.array([0.0, 1.0, 1.0, 2.0, 2.0])
        forecast_2 = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
        result = giacomini_white_test(
            forecast_1, forecast_2, actual, horizon=1, alternative="less"
        )
        differential = np.abs(forecast_1) - np.abs(forecast_2)
        expected = differential.mean() / (
            differential.std(ddof=1) / np.sqrt(len(differential))
        )
        self.assertAlmostEqual(result["statistic"], expected, places=12)
        self.assertLess(result["p_value"], 0.05)
        self.assertEqual(result["covariance_method"], "OLS")

    def test_multistep_uses_bartlett_hac(self):
        actual = np.zeros(6)
        forecast_1 = np.array([0.0, 2.0, 1.0, 4.0, 2.0, 5.0])
        forecast_2 = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 2.0])
        result = giacomini_white_test(
            forecast_1, forecast_2, actual, horizon=3
        )
        differential = np.abs(forecast_1) - np.abs(forecast_2)
        centered = differential - differential.mean()
        n = len(differential)
        long_run_variance = centered @ centered / (n - 1)
        for lag in (1, 2):
            autocovariance = centered[lag:] @ centered[:-lag] / (n - 1)
            long_run_variance += 2 * (1 - lag / 3) * autocovariance
        expected = differential.mean() / np.sqrt(long_run_variance / n)
        self.assertAlmostEqual(result["statistic"], expected, places=12)
        self.assertEqual(result["hac_lags"], 2)
        self.assertEqual(result["covariance_method"], "HAC-Bartlett(2)")

    def test_identical_forecasts_return_no_difference(self):
        actual = np.arange(5.0)
        forecast = actual + 0.5
        result = giacomini_white_test(forecast, forecast, actual)
        self.assertEqual(result["statistic"], 0.0)
        self.assertEqual(result["p_value"], 1.0)
        self.assertEqual(result["mean_loss_difference"], 0.0)


if __name__ == "__main__":
    unittest.main()
