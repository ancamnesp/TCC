"""Heatmaps of the average Chen-Liu weights by series and candidate model."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm

from forecast_combination import candidate_labels


BASE_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = BASE_DIR / "results"
REPORT_ROOT = BASE_DIR / "reports"
HORIZONS = (1, 3, 6, 12)
N_LAGS = 12
SUBSET_SIZE = 2


def load_average_weights(scenario: str, horizon: int) -> pd.DataFrame:
    """Average the weights over all estimation windows; rows are series."""
    weights_dir = RESULTS_ROOT / scenario / f"h{horizon:02d}" / "weights"
    files = sorted(weights_dir.glob("weights_*.csv.gz"))
    if not files:
        raise FileNotFoundError(
            f"No weight files in {weights_dir}; run execute_series.py first."
        )
    columns = candidate_labels(N_LAGS, SUBSET_SIZE)
    rows = {}
    for path in files:
        series_name = path.name[len("weights_"):-len(".csv.gz")]
        weights = pd.read_csv(path)[columns]
        rows[series_name] = weights.mean(axis=0)
    return pd.DataFrame(rows).T


def summarize(average: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Concentration measures computed from the average weights."""
    csr_columns = average.columns[1:-1]
    return pd.DataFrame({
        "h": horizon,
        "peso_media": average["Média"],
        "peso_csr": average[csr_columns].sum(axis=1),
        "peso_ar12": average[f"AR({N_LAGS})"],
        "max_peso": average.max(axis=1),
        "n_efetivo": 1.0 / (average**2).sum(axis=1),
    })


def order_rows(average: pd.DataFrame) -> pd.DataFrame:
    """Order series by the weight on the historical mean, then the AR(12)."""
    order = (
        average["Média"].rank(ascending=False, method="first")
        .sort_values().index
    )
    return average.loc[order]


def plot_heatmap(
    average: pd.DataFrame, horizon: int, output: Path, vmax: float
) -> None:
    data = order_rows(average)
    n_series, n_models = data.shape
    fig, ax = plt.subplots(figsize=(22, max(8, 0.17 * n_series + 3)))
    image = ax.imshow(
        data.to_numpy(), aspect="auto", cmap="viridis",
        norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax),
        interpolation="nearest",
    )
    ax.set_xticks(range(n_models))
    ax.set_xticklabels(data.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(n_series))
    ax.set_yticklabels(data.index, fontsize=6)
    # Separate the historical mean, the 66 CSR models and the AR(12).
    for boundary in (0.5, n_models - 1.5):
        ax.axvline(boundary, color="white", linewidth=1.2)
    ax.set_xlabel(
        "Modelo candidato (média | pares de defasagens do CSR | AR(12))"
    )
    ax.set_ylabel("Série")
    ax.set_title(
        f"Peso médio de Chen–Liu por janela de estimação — h={horizon}",
        fontsize=13, fontweight="bold",
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.01, fraction=0.025)
    colorbar.set_label("Peso médio (escala de raiz quadrada)")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="resultados_atualizados")
    args = parser.parse_args()

    output_dir = REPORT_ROOT / args.scenario / "heatmaps"
    output_dir.mkdir(parents=True, exist_ok=True)
    averages = {h: load_average_weights(args.scenario, h) for h in HORIZONS}
    # Common color scale so panels can be compared across horizons.
    vmax = max(float(avg.to_numpy().max()) for avg in averages.values())
    summaries = []
    for horizon, average in averages.items():
        average.index.name = "series"
        average.to_csv(output_dir / f"pesos_medios_h{horizon:02d}.csv")
        plot_heatmap(
            average, horizon, output_dir / f"heatmap_h{horizon:02d}.png", vmax
        )
        summaries.append(summarize(average, horizon))
        print(f"h={horizon}: {len(average)} séries, {average.shape[1]} modelos")

    summary = pd.concat(summaries)
    summary.index.name = "series"
    summary.to_csv(output_dir / "resumo_pesos.csv")
    overview = summary.groupby("h")[
        ["peso_media", "peso_csr", "peso_ar12", "max_peso", "n_efetivo"]
    ].mean()
    print(overview.round(4).to_string())
    print(f"Figuras salvas em {output_dir}")


if __name__ == "__main__":
    main()
