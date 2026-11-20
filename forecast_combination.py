"""
Econometric Forecast Combination Engine
Methodologies:
  1. Complete Subset Regressions (CSR) - Elliott, Gargano & Timmermann (2013)
  2. Asymptotically Optimal Combination Weights - Chen & Liu (2023)
  3. Encompassing Autoregressive AR(12) Benchmark
"""  

from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# 1. Regressor Matrix Construction
# ─────────────────────────────────────────────────────────────────────────────
def build_direct_ar_matrix(y_series, n_reg=12, horizon=1):
    """
    Construct a direct h-step autoregression.

    For each forecast origin s, the dependent variable is y_(s+h) and the
    regressors are [1, y_s, y_(s-1), ..., y_(s-n_reg+1)].  At h=1 this is
    exactly the usual one-step AR(n_reg) design.

    Parameters:
    -----------
    y_series : np.ndarray or pd.Series
        Observed univariate time series.
    horizon : int
        Direct forecast horizon h.

    Returns:
    --------
    Y : np.ndarray of shape (N,)
        Effective dependent observations y_(s+h).
    X : np.ndarray of shape (N, n_reg + 1)
        Column 0: intercept (1.0).
        Columns 1..n_reg: y_s, ..., y_(s-n_reg+1).
    """
    y = np.asarray(y_series, dtype=float)
    total_len = len(y)
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}.")
    first_target = n_reg - 1 + horizon
    if total_len <= first_target:
        raise ValueError(
            f"Series too short ({total_len} obs) for AR({n_reg}) at h={horizon}."
        )

    N = total_len - first_target
    Y = y[first_target:]
    X = np.zeros((N, n_reg + 1), dtype=float)
    X[:, 0] = 1.0  # Constant / intercept

    # Predictor column 1 is the value at the forecast origin; column 2 is
    # one month before the origin, and so forth.
    last_origin_exclusive = total_len - horizon
    for offset in range(n_reg):
        X[:, offset + 1] = y[
            n_reg - 1 - offset : last_origin_exclusive - offset
        ]

    return Y, X


def candidate_labels(n_reg=12, k=2):
    """Column labels of the Chen-Liu candidate pool, in weight-vector order."""
    pairs = combinations(range(1, n_reg + 1), k)
    return (
        ["Média"]
        + ["-".join(str(lag) for lag in comb) for comb in pairs]
        + [f"AR({n_reg})"]
    )


def build_ar_matrix(y_series, n_reg=12):
    """Backward-compatible alias for the one-step AR design."""
    return build_direct_ar_matrix(y_series, n_reg=n_reg, horizon=1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Simplex Quadratic Programming Solver
# ─────────────────────────────────────────────────────────────────────────────
def solve_simplex_qp(Omega, max_iter=1000, tol=1e-9, return_info=False):
    """
    Solves the quadratic programming optimization over the unit simplex:
        min_w  w^T Omega w
        s.t.   sum(w) = 1,  w >= 0

    Uses an active-set method and checks the Karush-Kuhn-Tucker conditions.
    A small ridge is added only when needed to make the numerical objective
    positive definite.
    """
    J = Omega.shape[0]
    Omega_sym = 0.5 * (Omega + Omega.T)
    min_eig = float(np.min(np.linalg.eigvalsh(Omega_sym)))
    ridge_added = 0.0
    if min_eig < 1e-8:
        ridge_added = abs(min_eig) + 1e-8
        Omega_sym += ridge_added * np.eye(J)

    free = list(range(J))
    zero = []
    converged = False
    iterations = max_iter
    kkt_residual = np.inf
    for iteration in range(1, max_iter + 1):
        H_free = Omega_sym[np.ix_(free, free)]
        ones = np.ones(len(free), dtype=float)
        kkt_system = np.block([
            [H_free, ones[:, None]],
            [ones[None, :], np.zeros((1, 1))],
        ])
        solution = np.linalg.solve(
            kkt_system, np.r_[np.zeros(len(free), dtype=float), 1.0]
        )
        w_free = solution[:-1]
        multiplier = float(solution[-1])

        # If the equality-constrained solution is outside the simplex,
        # bind its most negative component at zero and resolve.
        if float(np.min(w_free)) < -tol:
            remove_index = free[int(np.argmin(w_free))]
            free.remove(remove_index)
            zero.append(remove_index)
            continue

        w = np.zeros(J, dtype=float)
        w[free] = np.maximum(w_free, 0.0)
        w /= np.sum(w)
        reduced_gradient = Omega_sym @ w + multiplier

        # An inactive weight may leave zero only when its reduced gradient
        # violates dual feasibility.
        if zero:
            inactive_values = reduced_gradient[zero]
            if float(np.min(inactive_values)) < -tol:
                add_index = zero[int(np.argmin(inactive_values))]
                zero.remove(add_index)
                free.append(add_index)
                free.sort()
                continue

        active_residual = float(np.max(np.abs(reduced_gradient[free])))
        inactive_violation = (
            max(0.0, -float(np.min(reduced_gradient[zero]))) if zero else 0.0
        )
        kkt_residual = max(active_residual, inactive_violation)
        converged = kkt_residual <= max(tol, 1e-7)
        iterations = iteration
        break

    if not converged:
        raise RuntimeError(
            f"Simplex QP did not satisfy KKT conditions after {iterations} iterations "
            f"(residual={kkt_residual:.3e})."
        )

    info = {
        'converged': converged,
        'iterations': iterations,
        'min_eigenvalue_before_regularization': min_eig,
        'ridge_added': ridge_added,
        'simplex_sum_error': abs(float(np.sum(w)) - 1.0),
        'minimum_weight': float(np.min(w)),
        'kkt_residual': kkt_residual,
    }
    return (w, info) if return_info else w


# ─────────────────────────────────────────────────────────────────────────────
# 3. Asymptotically Optimal Weights Estimation (Chen & Liu, 2023)
# ─────────────────────────────────────────────────────────────────────────────
def estimate_optimal_weights(
    y_sample,
    n_reg=12,
    k=2,
    T_base=None,
    P=None,
    horizon=1,
    hac_lags=None,
    scheme="rolling",
    include_benchmarks=True,
):
    """
    Computes asymptotically optimal combination weights for candidate submodels
    as proposed by Chen & Liu (2023).

    Parameters:
    -----------
    y_sample : np.ndarray or pd.Series
        In-sample data used for model estimation.
    n_reg : int
        Number of autoregressive lags in the encompassing model (default: 12).
    k : int
        Number of active lags in CSR submodels (default: 2).
    T_base : int, optional
        Fixed initial effective in-sample size T for Chen & Liu's asymptotic normalization.
    P : int, optional
        Forecast sequence length.
    horizon : int
        Forecast horizon h (default: 1).
    hac_lags : int, optional
        Number of lags for Newey-West HAC covariance matrix when h > 1.
    scheme : {"rolling", "recursive", "fixed"}
        Estimation scheme. In Chen & Liu (2023, Theorem 1 and eq. 21):
        - "rolling" / "fixed": Omega_hat = A_hat + B_hat (free of lambda).
        - "recursive": Omega_hat = (ln(1 + lambda) / lambda) * A_hat + B_hat.
    include_benchmarks : bool
        If True (default), includes:
          - Intercept-only model (historical sample mean in the estimation window);
          - The C(n_reg, k) CSR submodels;
          - Full AR(n_reg) encompassing model.
        This matches the empirical candidate pool design of Chen & Liu (2023).
    """
    Y, X = build_direct_ar_matrix(
        y_sample, n_reg=n_reg, horizon=horizon
    )
    N, q = X.shape

    # Chen & Liu: T is the fixed initial in-sample size, while N is T_i,
    # the current sample size. Under rolling scheme, N = T_base = constant.
    if T_base is None:
        T_base = N
    T_base = int(T_base)
    if T_base <= 0 or T_base > N:
        raise ValueError(f"T_base must be in [1, {N}], got {T_base}.")
    if P is None or int(P) <= 0:
        raise ValueError("P must be the positive length of the forecast sequence.")
    P = int(P)

    # 1. Encompassing OLS estimation
    XtX = X.T @ X
    XtY = X.T @ Y
    theta_star = np.linalg.solve(XtX, XtY)
    residuals_star = Y - X @ theta_star

    # Sample moment matrix
    M_X = XtX / N

    # Heteroscedastic / Autocorrelation-consistent covariance of score X_t * epsilon_t
    # For h=1, errors are serially uncorrelated under conditional mean assumption -> White.
    # For h>1, multi-step direct forecast errors induce MA(h-1) autocorrelation -> Newey-West HAC.
    if hac_lags is None:
        hac_lags = max(0, int(horizon) - 1)
    else:
        hac_lags = max(0, int(hac_lags))

    U = X * residuals_star[:, None]
    W_X = (U.T @ U) / N
    for lag in range(1, min(hac_lags + 1, N)):
        Gamma_lag = (U[lag:].T @ U[:-lag]) / N
        weight = 1.0 - lag / (hac_lags + 1.0)
        W_X += weight * (Gamma_lag + Gamma_lag.T)
    W_X = 0.5 * (W_X + W_X.T)

    # 2. Candidate Submodel Pool
    lag_indices = list(range(1, n_reg + 1))
    comb_lags = list(combinations(lag_indices, k))

    if include_benchmarks:
        # Candidate 0: Intercept-only (historical mean)
        # Candidates 1..len(comb_lags): CSR submodels with k active lags
        # Candidate -1: Full AR(n_reg) encompassing model
        cols_list = (
            [[0]]
            + [[0] + list(comb) for comb in comb_lags]
            + [list(range(q))]
        )
        candidate_specs = ["mean"] + [tuple(comb) for comb in comb_lags] + ["ar_full"]
    else:
        cols_list = [[0] + list(comb) for comb in comb_lags]
        candidate_specs = [tuple(comb) for comb in comb_lags]

    J = len(cols_list)
    theta_j_list = []

    # Pre-allocate K matrices: K_j = S_j^T (S_j M_X S_j^T)^{-1} S_j
    K_matrices = np.zeros((J, q, q), dtype=float)
    vartheta = np.zeros((q, J), dtype=float)
    sqrt_T = np.sqrt(T_base)

    for j, c in enumerate(cols_list):
        # Submodel OLS solution: (X_j^T X_j)^{-1} X_j^T Y
        XtX_j = XtX[np.ix_(c, c)]
        XtY_j = XtY[c]
        theta_j = np.linalg.solve(XtX_j, XtY_j)
        theta_j_list.append(theta_j)

        # Inversion of submatrix
        M_jj_inv = np.linalg.inv(M_X[np.ix_(c, c)])
        K_matrices[j][np.ix_(c, c)] = M_jj_inv

        # Specification Bias component: vartheta_j = sqrt(T_base) * (theta_star - S_j^T theta_j)
        diff = theta_star.copy()
        diff[c] -= theta_j
        vartheta[:, j] = sqrt_T * diff

    # 3. Specification Bias Matrix (B_hat)
    B_hat = vartheta.T @ M_X @ vartheta
    B_hat = 0.5 * (B_hat + B_hat.T)

    # 4. Estimation Uncertainty Matrix (A_hat) - Chen & Liu (2023, Eq. 22 & A144)
    # By cyclic property of trace: trace(M_lj M_jj_inv W_jl M_ll_inv) = trace(M_X K_j W_X K_l)
    H_matrices = np.einsum('ab,jbc,cd->jad', M_X, K_matrices, W_X)
    A_hat = np.einsum('jab,lba->jl', H_matrices, K_matrices)
    A_hat = 0.5 * (A_hat + A_hat.T)

    # 5. Risk Matrix Omega_hat - Chen & Liu (2023, Eq. 14 & 21)
    lam_hat = P / T_base
    if scheme in ("rolling", "fixed"):
        weight_A = 1.0
    elif scheme == "recursive":
        weight_A = np.log1p(lam_hat) / lam_hat
    else:
        raise ValueError(
            f"Unknown scheme: {scheme}. Expected 'rolling', 'recursive', or 'fixed'."
        )

    Omega_hat = weight_A * A_hat + B_hat

    # 6. Weighting Strategies over the Candidate Pool
    w_opt, qp_info = solve_simplex_qp(Omega_hat, return_info=True)
    return {
        'w_opt': w_opt,
        'cols_list': cols_list,
        'candidate_specs': candidate_specs,
        'comb_lags': comb_lags,
        'theta_star': theta_star,
        'theta_j_list': theta_j_list,
        'Omega_hat': Omega_hat,
        'A_hat': A_hat,
        'B_hat': B_hat,
        'qp_info': qp_info,
        'T_base': T_base,
        'T_i': N,
        'P': P,
        'lambda_hat': lam_hat,
        'hac_lags': hac_lags,
        'scheme': scheme,
        'include_benchmarks': include_benchmarks,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Diebold-Mariano Test with Harvey-Leybourne-Newbold Small-Sample Correction
# ─────────────────────────────────────────────────────────────────────────────
def diebold_mariano_test(e_benchmark, e_model, h=1):
    """
    Computes the Diebold & Mariano (1995) test statistic with the small-sample
    correction of Harvey, Leybourne & Newbold (1997).
    H0: Both models have equal forecast accuracy (E[d_t] = 0).
    H1: Alternative model is superior (d_t > 0).
    """
    e1 = np.asarray(e_benchmark, dtype=float)
    e2 = np.asarray(e_model, dtype=float)
    P_len = len(e1)

    # Loss differential d_t = e_bench^2 - e_model^2
    d = e1**2 - e2**2
    d_mean = np.mean(d)

    # Sample autocovariances for forecast errors up to lag h-1
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0.0
    for lag in range(1, h):
        c = np.cov(d[lag:], d[:-lag])[0, 1]
        gamma_sum += 2.0 * c

    lr_var = (gamma_0 + gamma_sum) / P_len
    # Do not use an absolute cutoff: squared-error differentials can be very
    # small for transformed inflation series while still being informative.
    if not np.isfinite(lr_var) or lr_var <= 0.0:
        return {'dm_stat': np.nan, 'p_value': np.nan}

    dm_stat = d_mean / np.sqrt(lr_var)
    correction_term = (P_len + 1 - 2 * h + h * (h - 1) / P_len) / P_len
    if correction_term <= 0.0:
        return {'dm_stat': np.nan, 'p_value': np.nan}
    hln_corr = np.sqrt(correction_term)
    dm_stat_corrected = dm_stat * hln_corr

    p_value = 1.0 - stats.t.cdf(dm_stat_corrected, df=P_len - 1)

    return {
        'dm_stat': float(dm_stat_corrected),
        'p_value': float(p_value)
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. Giacomini-White Test (specification supplied by the advisor)
# ─────────────────────────────────────────────────────────────────────────────
def giacomini_white_test(
    forecast_model_1,
    forecast_model_2,
    actual,
    horizon=1,
    alternative="two-sided",
    hac_lags=None,
):
    """Test equal predictive ability using the advisor's GW specification.

    The loss differential is based on absolute forecast errors:

        d_t = |actual_t - forecast_1_t| - |actual_t - forecast_2_t|.

    A negative mean therefore favors model 1.  The test is the intercept-only
    regression described in ``GW_test.html``.  For h=1 it uses the usual OLS
    standard error of the mean.  For overlapping multi-step forecasts it uses
    a Bartlett/Newey-West HAC estimate, with h-1 lags by default.

    Parameters
    ----------
    alternative : {"two-sided", "less", "greater"}
        ``less`` tests whether model 1 has smaller expected absolute loss.
    """
    forecast_1 = np.asarray(forecast_model_1, dtype=float)
    forecast_2 = np.asarray(forecast_model_2, dtype=float)
    observed = np.asarray(actual, dtype=float)
    if forecast_1.ndim != 1 or forecast_2.ndim != 1 or observed.ndim != 1:
        raise ValueError("Forecasts and actual values must be one-dimensional.")
    if not (len(forecast_1) == len(forecast_2) == len(observed)):
        raise ValueError("Forecasts and actual values must have the same length.")
    if len(observed) < 3:
        raise ValueError("At least three forecasts are required for the GW test.")
    if not (
        np.isfinite(forecast_1).all()
        and np.isfinite(forecast_2).all()
        and np.isfinite(observed).all()
    ):
        raise ValueError("GW inputs must contain only finite values.")

    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}.")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError(f"Unknown alternative: {alternative}")

    loss_1 = np.abs(observed - forecast_1)
    loss_2 = np.abs(observed - forecast_2)
    differential = loss_1 - loss_2
    sample_size = len(differential)
    mean_difference = float(np.mean(differential))
    centered = differential - mean_difference

    if hac_lags is None:
        hac_lags = max(0, horizon - 1)
    hac_lags = int(hac_lags)
    if hac_lags < 0 or hac_lags >= sample_size:
        raise ValueError(
            f"hac_lags must be between 0 and {sample_size - 1}, got {hac_lags}."
        )

    if hac_lags == 0:
        long_run_variance = float(np.var(differential, ddof=1))
        covariance_method = "OLS" if horizon == 1 else "HAC-Bartlett(0)"
    else:
        # Finite-sample-adjusted autocovariances and Bartlett weights.
        long_run_variance = float(centered @ centered / (sample_size - 1))
        for lag in range(1, hac_lags + 1):
            autocovariance = float(
                centered[lag:] @ centered[:-lag] / (sample_size - 1)
            )
            bartlett_weight = 1.0 - lag / (hac_lags + 1.0)
            long_run_variance += 2.0 * bartlett_weight * autocovariance
        covariance_method = f"HAC-Bartlett({hac_lags})"

    scale = max(float(np.mean(differential**2)), np.finfo(float).tiny)
    tolerance = np.finfo(float).eps * scale
    if long_run_variance < -tolerance:
        raise ValueError(
            "Estimated HAC long-run variance is negative; the GW statistic "
            "is not numerically valid for this sample."
        )
    if long_run_variance <= tolerance:
        statistic = 0.0 if abs(mean_difference) <= np.sqrt(tolerance) else np.nan
    else:
        standard_error = np.sqrt(long_run_variance / sample_size)
        statistic = mean_difference / standard_error

    if np.isnan(statistic):
        p_value = np.nan
    elif alternative == "two-sided":
        p_value = 2.0 * stats.norm.sf(abs(statistic))
    elif alternative == "less":
        p_value = stats.norm.cdf(statistic)
    else:
        p_value = stats.norm.sf(statistic)

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "mean_loss_difference": mean_difference,
        "loss": "absolute_error",
        "alternative": alternative,
        "horizon": horizon,
        "hac_lags": hac_lags,
        "covariance_method": covariance_method,
        "n_forecasts": sample_size,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. Out-of-Sample Forecasting Engine (Rolling / Recursive)
# ─────────────────────────────────────────────────────────────────────────────
def run_recursive_forecasts(
    y_series,
    dates=None,
    n_reg=12,
    k=2,
    T_initial=120,
    P=None,
    horizon=1,
    hac_lags=None,
    scheme="rolling",
    include_benchmarks=True,
):
    """
    Executes an out-of-sample forecasting routine comparing:
      1. Encompassing AR(n_reg) OLS Model
      2. Equal-Weighted CSR (Elliott et al., 2013)
      3. Asymptotically Optimal Combined Model (Chen & Liu, 2023)
      4. Historical Mean Benchmark

    Parameters:
    -----------
    y_series : np.ndarray or pd.Series
        Complete observed time series.
    dates : list or pd.Series, optional
        Date references associated with each observation.
    n_reg : int
        Autoregressive lag order (default: 12).
    k : int
        Submodel active lag size (default: 2).
    T_initial : int
        Number of observations in the estimation window (default: 120).
    P : int, optional
        Out-of-sample sequence length for evaluation.
    horizon : int
        Forecast horizon (default: 1).
    hac_lags : int, optional
        Number of lags for Newey-West HAC covariance estimator in Chen-Liu weights.
        Defaults to max(0, horizon - 1).
    scheme : {"rolling", "recursive"}
        Estimation scheme (default: "rolling").
        - "rolling": estimation window length is kept fixed at T_initial.
        - "recursive": expanding window sample starting from period 0.
    include_benchmarks : bool
        If True (default), the candidate pool includes the historical mean
        (intercept-only), the C(n_reg, k) CSR submodels, and the full AR(n_reg).

    Returns:
    --------
    results_df : pd.DataFrame
        Table containing realized values, model forecasts, and squared errors.
    metrics : dict
        Summary dictionary with MSE, RMSE, R2_OOS, and statistical tests.
    weights_history : list
        Chronological list of optimal combination weight vectors.
    comb_lags : list
        Lag combinations evaluated in the CSR submodel pool.
    """
    y = np.asarray(y_series, dtype=float)
    total_len = len(y)
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}.")

    if T_initial + horizon > total_len:
        raise ValueError(
            f"T_initial ({T_initial}) plus horizon ({horizon}) exceeds "
            f"the available sample ({total_len})."
        )

    # Forecast origins are common across horizons. With T_initial=120, the
    # first origin is observation 119; its h-step target is 119+h.
    available_forecasts = total_len - T_initial - horizon + 1
    p_eff = available_forecasts if P is None else int(P)
    if p_eff <= 0 or p_eff > available_forecasts:
        raise ValueError(
            f"P ({p_eff}) must be between 1 and the available forecast count "
            f"({available_forecasts})."
        )
    forecast_origins = list(range(T_initial - 1, T_initial - 1 + p_eff))
    n_forecasts = len(forecast_origins)
    T_base = T_initial - n_reg - horizon + 1
    if T_base <= 0:
        raise ValueError(
            f"T_initial ({T_initial}) is too short for n_reg={n_reg} and "
            f"horizon={horizon}."
        )
    if dates is not None and len(dates) != total_len:
        raise ValueError("dates and y_series must have the same length.")

    lag_indices = list(range(1, n_reg + 1))
    comb_lags = list(combinations(lag_indices, k))

    records = []
    weights_history = []
    qp_diagnostics = []

    scheme_label = "rolling-window" if scheme == "rolling" else "recursive"
    print(
        f">> Running direct h={horizon} {scheme_label} forecast evaluation "
        f"({n_forecasts} periods, window size={T_initial})..."
    )

    for origin_index in forecast_origins:
        target_index = origin_index + horizon
        if scheme == "rolling":
            start_index = origin_index + 1 - T_initial
            y_sample = y[start_index : origin_index + 1]
        else:
            y_sample = y[: origin_index + 1]

        # Estimate weights and parameters
        res = estimate_optimal_weights(
            y_sample,
            n_reg=n_reg,
            k=k,
            T_base=T_base,
            P=p_eff,
            horizon=horizon,
            hac_lags=hac_lags,
            scheme=scheme,
            include_benchmarks=include_benchmarks,
        )

        w_opt = res['w_opt']
        theta_star = res['theta_star']
        thetas_j = res['theta_j_list']
        cols_list = res['cols_list']

        weights_history.append(w_opt)
        qp_diagnostics.append(res['qp_info'])

        # Direct h-step regressors: [1, y_origin, ..., y_(origin-n_reg+1)].
        X_next = np.zeros(n_reg + 1, dtype=float)
        X_next[0] = 1.0
        for offset in range(n_reg):
            X_next[offset + 1] = y[origin_index - offset]

        # 1. Encompassing model forecast
        y_pred_encompassing = float(X_next @ theta_star)

        # 2. Candidate submodel forecasts
        y_preds_j = np.zeros(len(cols_list), dtype=float)
        for j_idx, cols in enumerate(cols_list):
            X_j_next = X_next[cols]
            y_preds_j[j_idx] = float(X_j_next @ thetas_j[j_idx])

        # 3. Equal-Weighted CSR (average of the C(n_reg, k) CSR submodels)
        if include_benchmarks:
            # Model 0 is mean, Model -1 is AR full; indices 1..-1 are the CSR submodels
            y_preds_csr = y_preds_j[1:-1]
        else:
            y_preds_csr = y_preds_j
        y_pred_ew = float(np.mean(y_preds_csr))

        # 4. Chen & Liu (2023) Optimal Combined Forecast
        y_pred_opt = float(y_preds_j @ w_opt)

        # 5. Historical Mean Benchmark (sample mean of the estimation window)
        y_pred_mean = float(y_preds_j[0]) if include_benchmarks else float(np.mean(y_sample))

        actual_val = float(y[target_index])
        date_ref = dates[target_index] if dates is not None else target_index
        origin_ref = dates[origin_index] if dates is not None else origin_index

        records.append({
            'time_index': target_index,
            'origin_index': origin_index,
            'date': date_ref,
            'origin_date': origin_ref,
            'horizon': horizon,
            'actual': actual_val,
            'forecast_ar12': y_pred_encompassing,
            'forecast_csr_equal': y_pred_ew,
            'forecast_chen_liu': y_pred_opt,
            'forecast_historical_mean': y_pred_mean,
            'squared_error_ar12': (actual_val - y_pred_encompassing)**2,
            'squared_error_csr_equal': (actual_val - y_pred_ew)**2,
            'squared_error_chen_liu': (actual_val - y_pred_opt)**2,
            'squared_error_historical_mean': (actual_val - y_pred_mean)**2,
        })

    results_df = pd.DataFrame(records)
    metrics = evaluate_forecast_metrics(results_df, horizon=horizon)
    metrics.update({
        'horizon': horizon,
        'scheme': scheme,
        'candidate_count': len(cols_list),
        'hac_lags_weights': max(0, horizon - 1) if hac_lags is None else int(hac_lags),
        'T_initial_raw': T_initial,
        'T_base_effective': T_base,
        'P_forecasts': p_eff,
        'lambda_hat': p_eff / T_base,
        'qp_convergence_rate': float(np.mean([d['converged'] for d in qp_diagnostics])),
        'qp_max_ridge_added': float(max(d['ridge_added'] for d in qp_diagnostics)),
        'qp_max_simplex_sum_error': float(max(d['simplex_sum_error'] for d in qp_diagnostics)),
    })

    return results_df, metrics, weights_history, comb_lags


run_rolling_forecasts = run_recursive_forecasts


# ─────────────────────────────────────────────────────────────────────────────
# 7. Performance Evaluation Metrics
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_forecast_metrics(results_df, horizon=1):
    """
    Computes Out-of-Sample MSE, RMSE, R2_OOS (Campbell & Thompson, 2008),
    and Diebold-Mariano test statistics.
    """
    mse_ar = results_df['squared_error_ar12'].mean()
    mse_ew = results_df['squared_error_csr_equal'].mean()
    mse_opt = results_df['squared_error_chen_liu'].mean()
    mse_bmk = results_df['squared_error_historical_mean'].mean()

    r2_oos_ar = (1.0 - mse_ar / mse_bmk) * 100.0
    r2_oos_ew = (1.0 - mse_ew / mse_bmk) * 100.0
    r2_oos_opt = (1.0 - mse_opt / mse_bmk) * 100.0

    ganho_vs_ar = (1.0 - mse_opt / mse_ar) * 100.0
    ganho_vs_ew = (1.0 - mse_opt / mse_ew) * 100.0

    e_ar = results_df['actual'] - results_df['forecast_ar12']
    e_ew = results_df['actual'] - results_df['forecast_csr_equal']
    e_opt = results_df['actual'] - results_df['forecast_chen_liu']

    dm_vs_ar = diebold_mariano_test(e_ar, e_opt, h=horizon)
    dm_vs_ew = diebold_mariano_test(e_ew, e_opt, h=horizon)

    # Advisor's GW specification: Chen-Liu is model 1.  Negative loss
    # differential favors Chen-Liu; the bilateral p-value tests any difference
    # and the one-sided p-value specifically tests whether Chen-Liu is better.
    gw_vs_ar = giacomini_white_test(
        results_df['forecast_chen_liu'],
        results_df['forecast_ar12'],
        results_df['actual'],
        horizon=horizon,
        alternative="two-sided",
    )
    gw_vs_ar_cl_better = giacomini_white_test(
        results_df['forecast_chen_liu'],
        results_df['forecast_ar12'],
        results_df['actual'],
        horizon=horizon,
        alternative="less",
    )
    gw_vs_ew = giacomini_white_test(
        results_df['forecast_chen_liu'],
        results_df['forecast_csr_equal'],
        results_df['actual'],
        horizon=horizon,
        alternative="two-sided",
    )
    gw_vs_ew_cl_better = giacomini_white_test(
        results_df['forecast_chen_liu'],
        results_df['forecast_csr_equal'],
        results_df['actual'],
        horizon=horizon,
        alternative="less",
    )

    return {
        'mse_ar12': mse_ar,
        'mse_csr_equal': mse_ew,
        'mse_csr_optimal': mse_opt,
        'mse_media_hist': mse_bmk,
        'rmse_ar12': np.sqrt(mse_ar),
        'rmse_csr_equal': np.sqrt(mse_ew),
        'rmse_csr_optimal': np.sqrt(mse_opt),
        'rmse_media_hist': np.sqrt(mse_bmk),
        'r2_oos_ar12': r2_oos_ar,
        'r2_oos_csr_equal': r2_oos_ew,
        'r2_oos_csr_optimal': r2_oos_opt,
        'ganho_vs_ar12_pct': ganho_vs_ar,
        'ganho_vs_ew_pct': ganho_vs_ew,
        'dm_test_vs_ar12': dm_vs_ar,
        'dm_test_vs_csr_equal': dm_vs_ew,
        'gw_abs_vs_ar12_stat': gw_vs_ar['statistic'],
        'gw_abs_vs_ar12_mean_loss_diff': gw_vs_ar['mean_loss_difference'],
        'gw_abs_vs_ar12_p_two_sided': gw_vs_ar['p_value'],
        'gw_abs_vs_ar12_p_chen_liu_better': gw_vs_ar_cl_better['p_value'],
        'gw_abs_vs_csr_equal_stat': gw_vs_ew['statistic'],
        'gw_abs_vs_csr_equal_mean_loss_diff': gw_vs_ew['mean_loss_difference'],
        'gw_abs_vs_csr_equal_p_two_sided': gw_vs_ew['p_value'],
        'gw_abs_vs_csr_equal_p_chen_liu_better': gw_vs_ew_cl_better['p_value'],
        'gw_loss': gw_vs_ar['loss'],
        'gw_covariance_method': gw_vs_ar['covariance_method'],
        'gw_hac_lags': gw_vs_ar['hac_lags'],
    }
