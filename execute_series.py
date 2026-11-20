"""Run the recursive forecast evaluation for the configured scenarios."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_combination import candidate_labels, run_recursive_forecasts


BASE_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = BASE_DIR / "results"
N_LAGS = 12
SUBSET_SIZE = 2
DEFAULT_WORKERS = max(1, min(5, (os.cpu_count() or 4) - 1))

SERIES_BRAZIL = [
    "ANBIMA12_IBVSP12",
    "BM12_DEVM12",
    "PRECOS12_INPC12",
    "PRECOS12_IPCATC12",
    "SEADE12_TDAGSP12",
]

SCENARIOS = {
    "resultados_principais": {
        "data_file": BASE_DIR / "dados_ufrgs.csv",
        "date_column": "data",
        "start": "1996-01-01",
        "end": "2019-06-01",
        "initial_window": 120,
        "horizons": (1, 3, 6, 12),
        "forecast_count": None,
        "series": SERIES_BRAZIL,
    },
    "resultados_atualizados": {
        "data_file": BASE_DIR / "usa_data.csv",
        "date_column": "date",
        "start": "1960-01-01",
        "end": "2025-06-01",
        "initial_window": 504,
        "horizons": (1, 3, 6, 12),
        "forecast_count": None,
        "series": None,  # All series from usa_data.csv
    },
    "resultados_medeiros": {
        "data_file": BASE_DIR / "dados_Medeiros.csv",
        "date_column": "Unnamed: 0",
        "date_format": "%m/%d/%Y",
        "start": "1960-02-01",
        "end": "2015-12-01",
        "initial_window": 504,
        "horizons": (1, 3, 6, 12),
        "forecast_count": None,
        "series": None,
    },
}


def load_scenario_data(config: dict) -> pd.DataFrame:
    data_file = Path(config["data_file"])
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")
    date_col = config.get("date_column", "data")
    df = pd.read_csv(data_file)
    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' not found in {data_file}")
    df[date_col] = pd.to_datetime(df[date_col], format=config.get("date_format"))
    df = df.set_index(date_col).sort_index()
    unwanted = [c for c in df.columns if c.startswith("Unnamed")]
    if unwanted:
        df = df.drop(columns=unwanted)
    return df


def process_one(args):
    (
        scenario, series_name, values, dates, t_initial, p_forecasts,
        horizon, output_dir,
    ) = args
    started = time.time()
    try:
        forecasts, metrics, weights, _ = run_recursive_forecasts(
            y_series=values,
            dates=dates,
            n_reg=N_LAGS,
            k=SUBSET_SIZE,
            T_initial=t_initial,
            P=p_forecasts,
            horizon=horizon,
            scheme="rolling",
            include_benchmarks=True,
        )
        metrics.update({
            "scenario": scenario,
            "series": series_name,
            "elapsed_seconds": round(time.time() - started, 2),
        })
        forecasts.to_csv(output_dir / f"forecast_{series_name}.csv", index=False)
        weights_dir = output_dir.parent / "weights"
        weights_dir.mkdir(exist_ok=True)
        weights_df = pd.DataFrame(
            np.vstack(weights), columns=candidate_labels(N_LAGS, SUBSET_SIZE)
        )
        weights_df.insert(0, "origin_date", forecasts["origin_date"].to_numpy())
        weights_df.to_csv(
            weights_dir / f"weights_{series_name}.csv.gz", index=False
        )
        return metrics, None
    except Exception as exc:
        return None, (series_name, str(exc))


def validate_monthly_sample(series: pd.Series, start: str, end: str) -> None:
    expected_dates = pd.date_range(start, end, freq="MS")
    if len(series) != len(expected_dates):
        raise ValueError(
            f"{series.name}: expected {len(expected_dates)} observations, "
            f"found {len(series)}."
        )
    if not series.index.equals(expected_dates):
        missing = expected_dates.difference(series.index)
        raise ValueError(f"{series.name}: irregular monthly sample; missing={missing.tolist()}.")


def run_scenario(scenario: str, config: dict, max_workers: int = DEFAULT_WORKERS) -> None:
    scenario_dir = RESULTS_ROOT / scenario
    df = load_scenario_data(config)
    series_names = config["series"]
    if series_names is None:
        series_names = list(df.columns)

    end = config["end"]
    if end is None:
        end = min(df[name].last_valid_index() for name in series_names)
    start = config["start"]
    sample = df.loc[start:end, series_names]
    tasks = []
    for horizon in config["horizons"]:
        forecasts_dir = scenario_dir / f"h{horizon:02d}" / "forecasts"
        forecasts_dir.mkdir(parents=True, exist_ok=True)
        available = len(sample) - config["initial_window"] - horizon + 1
        p_forecasts = config["forecast_count"] or available
        if p_forecasts > available:
            raise ValueError(
                f"{scenario}, h={horizon}: requested P={p_forecasts}, "
                f"but only {available} forecasts are available."
            )
        for series_name in series_names:
            series = sample[series_name].dropna()
            validate_monthly_sample(series, start, str(pd.Timestamp(end).date()))
            tasks.append((
                scenario,
                series_name,
                series.to_numpy(),
                series.index.tolist(),
                config["initial_window"],
                p_forecasts,
                horizon,
                forecasts_dir,
            ))

    metrics_rows = []
    errors = []
    print(
        f"Starting {scenario}: {len(tasks)} tasks ({len(series_names)} series × "
        f"{len(config['horizons'])} horizons) using {max_workers} worker processes..."
    )
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_one, task): task[1] for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            metrics, error = future.result()
            if error:
                errors.append(error)
                print(f"[{scenario} {completed}/{len(tasks)}] ERROR {error[0]}: {error[1]}")
            else:
                metrics_rows.append(metrics)
                if completed % 10 == 0 or completed == len(tasks) or len(tasks) <= 20:
                    print(
                        f"[{scenario} {completed}/{len(tasks)}] h={metrics['horizon']} "
                        f"{metrics['series']} | "
                        f"RMSE CL={metrics['rmse_csr_optimal']:.4f} | "
                        f"RMSE AR12={metrics['rmse_ar12']:.4f} | "
                        f"RMSE CSR={metrics['rmse_csr_equal']:.4f} | "
                        f"gain={metrics['ganho_vs_ew_pct']:.2f}%"
                    )

    if errors:
        raise RuntimeError(f"Scenario {scenario} failed: {errors}")

    metrics_df = pd.DataFrame(metrics_rows).sort_values(["horizon", "series"])
    metrics_df.to_csv(scenario_dir / "metrics.csv", index=False)
    print(f"Metrics saved to {scenario_dir / 'metrics.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        action="append",
        help="Scenario to run; may be repeated. Default: all scenarios.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of parallel worker processes (default: {DEFAULT_WORKERS}).",
    )
    args = parser.parse_args()
    selected = args.scenario or list(SCENARIOS)
    for scenario in selected:
        config = SCENARIOS[scenario]
        run_scenario(scenario, config, max_workers=args.workers)
    print(f"Results saved to {RESULTS_ROOT}")


if __name__ == "__main__":
    main()
