"""Create the RMSE tables and forecast plots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = BASE_DIR / "results"
REPORT_ROOT = BASE_DIR / "reports"

SERIES_BRAZIL = [
    "ANBIMA12_IBVSP12",
    "BM12_DEVM12",
    "PRECOS12_INPC12",
    "PRECOS12_IPCATC12",
    "SEADE12_TDAGSP12",
]

LABELS = {
    "ANBIMA12_IBVSP12": "IBOVESPA (retorno)",
    "BM12_DEVM12": "M1 - depósitos à vista (log-diferença)",
    "PRECOS12_INPC12": "INPC (inflação)",
    "PRECOS12_IPCATC12": "IPCA – Transporte",
    "SEADE12_TDAGSP12": "Taxa de Desemprego (SP)",
}

SCENARIO_LABELS = {
    "resultados_principais": "Especificação principal — cinco séries Brasil",
    "resultados_atualizados": "Amostra atualizada — dados dos EUA (FRED-MD)",
    "resultados_medeiros": "Dados dos EUA — base Medeiros",
}


def make_table(
    metrics: pd.DataFrame, output_dir: Path, scenario: str, horizon: int
) -> pd.DataFrame:
    indexed = metrics.set_index("series")
    rows = []
    scenario_series = list(indexed.index)
    for series_name in scenario_series:
        row = indexed.loc[series_name]
        rows.append({
            "Série": LABELS.get(series_name, series_name),
            "h": horizon,
            "RMSE AR(12)": row["rmse_ar12"],
            "RMSE CSR igual": row["rmse_csr_equal"],
            "RMSE Chen–Liu": row["rmse_csr_optimal"],
            "Ganho MSE vs CSR igual (%)": row["ganho_vs_ew_pct"],
            "T efetivo": int(row["T_base_effective"]),
            "P": int(row["P_forecasts"]),
            "lambda=P/T": row["lambda_hat"],
        })

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "rmse.csv", index=False)

    display = table.copy()
    numeric_cols = [
        "RMSE AR(12)", "RMSE CSR igual", "RMSE Chen–Liu",
        "Ganho MSE vs CSR igual (%)", "lambda=P/T",
    ]
    display[numeric_cols] = display[numeric_cols].round(4)

    with (output_dir / "rmse.md").open("w", encoding="utf-8") as handle:
        handle.write(f"# {SCENARIO_LABELS[scenario]} — horizonte h={horizon}\n\n")

        # Summary statistics
        n_total = len(table)
        cl_beats_ar = (table["RMSE Chen–Liu"] < table["RMSE AR(12)"]).sum()
        cl_beats_csr = (table["RMSE Chen–Liu"] < table["RMSE CSR igual"]).sum()
        mean_gain_csr = table["Ganho MSE vs CSR igual (%)"].mean()
        median_gain_csr = table["Ganho MSE vs CSR igual (%)"].median()

        summary_df = pd.DataFrame([{
            "Total de Séries": n_total,
            "Chen-Liu < AR(12) (%)": f"{100 * cl_beats_ar / n_total:.1f}% ({cl_beats_ar}/{n_total})",
            "Chen-Liu < CSR igual (%)": f"{100 * cl_beats_csr / n_total:.1f}% ({cl_beats_csr}/{n_total})",
            "Ganho Médio vs CSR (%)": f"{mean_gain_csr:.2f}%",
            "Ganho Mediano vs CSR (%)": f"{median_gain_csr:.2f}%",
            "RMSE Médio AR(12)": f"{table['RMSE AR(12)'].mean():.4f}",
            "RMSE Médio CSR": f"{table['RMSE CSR igual'].mean():.4f}",
            "RMSE Médio Chen-Liu": f"{table['RMSE Chen–Liu'].mean():.4f}",
        }])
        handle.write("### Resumo Agregado\n\n")
        handle.write(summary_df.to_markdown(index=False))
        handle.write("\n\n### Tabela Detalhada por Série\n\n")
        handle.write(display.to_markdown(index=False))
        handle.write(
            "\n\n*O ganho percentual é calculado sobre o MSE; valores positivos "
            "favorecem Chen–Liu em relação ao CSR com pesos iguais.*\n"
        )
    return table


def make_gw_table(
    metrics: pd.DataFrame, output_dir: Path, scenario: str, horizon: int
) -> pd.DataFrame:
    """Write pairwise Giacomini-White results supplied in the metrics."""
    rows = []
    indexed = metrics.set_index("series")
    scenario_series = list(indexed.index)
    comparisons = [
        (
            "AR(12)",
            "gw_abs_vs_ar12_stat",
            "gw_abs_vs_ar12_mean_loss_diff",
            "gw_abs_vs_ar12_p_two_sided",
            "gw_abs_vs_ar12_p_chen_liu_better",
        ),
        (
            "CSR igual",
            "gw_abs_vs_csr_equal_stat",
            "gw_abs_vs_csr_equal_mean_loss_diff",
            "gw_abs_vs_csr_equal_p_two_sided",
            "gw_abs_vs_csr_equal_p_chen_liu_better",
        ),
    ]
    for series_name in scenario_series:
        row = indexed.loc[series_name]
        for comparator, stat_col, diff_col, two_sided_col, one_sided_col in comparisons:
            difference = float(row[diff_col])
            rows.append({
                "Série": LABELS.get(series_name, series_name),
                "h": horizon,
                "Comparação": f"Chen–Liu × {comparator}",
                "Diferença MAE (CL - comparador)": difference,
                "Estatística GW": row[stat_col],
                "p bilateral": row[two_sided_col],
                "p unilateral (CL melhor)": row[one_sided_col],
                "p unilateral (comparador melhor)": (
                    1.0 - row[one_sided_col]
                ),
                "Menor MAE": "Chen–Liu" if difference < 0 else comparator,
                "Diferença significativa a 5%": (
                    "Sim" if row[two_sided_col] < 0.05 else "Não"
                ),
            })

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "giacomini_white.csv", index=False)
    display = table.copy()
    display["Diferença MAE (CL - comparador)"] = display[
        "Diferença MAE (CL - comparador)"
    ].map(lambda value: f"{value:.6g}")
    display["Estatística GW"] = display["Estatística GW"].map(
        lambda value: f"{value:.4f}"
    )
    for p_column in (
        "p bilateral",
        "p unilateral (CL melhor)",
        "p unilateral (comparador melhor)",
    ):
        display[p_column] = display[p_column].map(
            lambda value: "<0.0001" if value < 0.0001 else f"{value:.4f}"
        )
    with (output_dir / "giacomini_white.md").open("w", encoding="utf-8") as handle:
        handle.write(
            f"# Teste de Giacomini–White — {SCENARIO_LABELS[scenario]} — "
            f"h={horizon}\n\n"
        )
        # Summary counts
        n_series = len(scenario_series)
        gw_ar = table[table["Comparação"] == "Chen–Liu × AR(12)"]
        gw_csr = table[table["Comparação"] == "Chen–Liu × CSR igual"]

        ar_lower_mae = (gw_ar["Diferença MAE (CL - comparador)"] < 0).sum()
        ar_sig_5 = (gw_ar["p unilateral (CL melhor)"] < 0.05).sum()
        ar_better_sig_5 = (
            gw_ar["p unilateral (comparador melhor)"] < 0.05
        ).sum()
        ar_two_5 = (gw_ar["p bilateral"] < 0.05).sum()

        csr_lower_mae = (gw_csr["Diferença MAE (CL - comparador)"] < 0).sum()
        csr_sig_5 = (gw_csr["p unilateral (CL melhor)"] < 0.05).sum()
        csr_better_sig_5 = (
            gw_csr["p unilateral (comparador melhor)"] < 0.05
        ).sum()
        csr_two_5 = (gw_csr["p bilateral"] < 0.05).sum()

        gw_summary = pd.DataFrame([
            {
                "Comparador": "AR(12)",
                "CL com Menor MAE": f"{ar_lower_mae}/{n_series} ({100*ar_lower_mae/n_series:.1f}%)",
                "CL Superior a 5% (unilateral)": f"{ar_sig_5}/{n_series} ({100*ar_sig_5/n_series:.1f}%)",
                "Comparador Superior a 5% (unilateral)": f"{ar_better_sig_5}/{n_series} ({100*ar_better_sig_5/n_series:.1f}%)",
                "Diferença Significativa a 5% (bilateral)": f"{ar_two_5}/{n_series} ({100*ar_two_5/n_series:.1f}%)",
            },
            {
                "Comparador": "CSR igual",
                "CL com Menor MAE": f"{csr_lower_mae}/{n_series} ({100*csr_lower_mae/n_series:.1f}%)",
                "CL Superior a 5% (unilateral)": f"{csr_sig_5}/{n_series} ({100*csr_sig_5/n_series:.1f}%)",
                "Comparador Superior a 5% (unilateral)": f"{csr_better_sig_5}/{n_series} ({100*csr_better_sig_5/n_series:.1f}%)",
                "Diferença Significativa a 5% (bilateral)": f"{csr_two_5}/{n_series} ({100*csr_two_5/n_series:.1f}%)",
            },
        ])
        handle.write("### Resumo dos Testes de Giacomini–White\n\n")
        handle.write(gw_summary.to_markdown(index=False))
        handle.write("\n\n### Tabela Detalhada por Série\n\n")
        handle.write(display.to_markdown(index=False))
        handle.write(
            "\n\n*A perda é o erro absoluto. Diferença MAE negativa favorece "
            "Chen–Liu. O p-valor bilateral testa igualdade de capacidade "
            "preditiva. Os testes unilaterais são reportados nas duas direções: "
            "Chen–Liu melhor e comparador melhor. Para h>1, a covariância é "
            "HAC-Bartlett com h−1 defasagens.*\n"
        )
    return table


def make_graphs(
    forecasts_dir: Path, output_dir: Path, scenario: str, horizon: int
) -> None:
    styles = {
        "actual": ("black", "Realizado", 2.0, "-"),
        "forecast_ar12": ("#d95f02", "AR(12)", 1.2, "--"),
        "forecast_csr_equal": ("#7570b3", "CSR igual", 1.2, "-."),
        "forecast_chen_liu": ("#1b9e77", "Chen–Liu", 1.5, "-"),
    }
    forecast_files = sorted(forecasts_dir.glob("forecast_*.csv"))
    for path in forecast_files:
        series_name = path.stem.replace("forecast_", "")
        forecasts = pd.read_csv(path, parse_dates=["date"])
        period_label = (
            f"{forecasts['date'].min():%b/%Y}–{forecasts['date'].max():%b/%Y}"
        )

        fig, ax = plt.subplots(figsize=(12, 4.8))
        for column, (color, label, width, line_style) in styles.items():
            ax.plot(
                forecasts["date"], forecasts[column], color=color, label=label,
                linewidth=width, linestyle=line_style, alpha=0.9,
            )
        display_name = LABELS.get(series_name, series_name)
        ax.set_title(
            f"{display_name}\n{SCENARIO_LABELS[scenario]} — "
            f"h={horizon} ({period_label})",
            fontsize=12, fontweight="bold",
        )
        ax.set_xlabel("Data")
        ax.set_ylabel("Valor transformado")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="best", fontsize=8, ncol=3, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(output_dir / f"plot_{series_name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def validate_metrics(metrics: pd.DataFrame, scenario: str, horizon: int) -> None:
    if scenario == "resultados_principais":
        expected_by_horizon = {1: (162, 108), 3: (160, 106), 6: (157, 103), 12: (151, 97)}
        expected_p, expected_t = expected_by_horizon[horizon]
        expected_series = set(SERIES_BRAZIL)
        if set(metrics["series"]) != expected_series:
            raise ValueError(f"{scenario}, h={horizon}: conjunto de séries incorreto.")
    elif scenario == "resultados_atualizados":
        expected_by_horizon = {1: (282, 492), 3: (280, 490), 6: (277, 487), 12: (271, 481)}
        expected_p, expected_t = expected_by_horizon[horizon]
        data_columns = pd.read_csv(BASE_DIR / "usa_data.csv", nrows=0).columns
        expected_series = {
            column for column in data_columns
            if column != "date" and not column.startswith("Unnamed")
        }
        actual_series = set(metrics["series"])
        if actual_series != expected_series:
            missing = sorted(expected_series - actual_series)
            unexpected = sorted(actual_series - expected_series)
            raise ValueError(
                f"{scenario}, h={horizon}: conjunto de séries divergente; "
                f"faltando={missing}, inesperadas={unexpected}."
            )
    elif scenario == "resultados_medeiros":
        expected_by_horizon = {1: (167, 492), 3: (165, 490), 6: (162, 487), 12: (156, 481)}
        expected_p, expected_t = expected_by_horizon[horizon]
        columns = pd.read_csv(BASE_DIR / "dados_Medeiros.csv", nrows=0).columns
        expected_series = set(columns) - {"Unnamed: 0"}
        actual_series = set(metrics["series"])
        if actual_series != expected_series or len(metrics) != len(expected_series):
            raise ValueError(
                f"{scenario}, h={horizon}: conjunto de séries divergente; "
                f"faltando={sorted(expected_series - actual_series)}, "
                f"inesperadas={sorted(actual_series - expected_series)} "
                "ou séries duplicadas."
            )
    else:
        raise ValueError(f"Cenário desconhecido: {scenario}.")
    if not (metrics["P_forecasts"] == expected_p).all():
        raise ValueError(f"{scenario}, h={horizon}: P diferente de {expected_p}.")
    if not (metrics["T_base_effective"] == expected_t).all():
        raise ValueError(f"{scenario}, h={horizon}: T efetivo diferente de {expected_t}.")
    if not (metrics["qp_max_simplex_sum_error"] <= 1e-10).all():
        raise ValueError(f"{scenario}, h={horizon}: pesos não somam 1 dentro da tolerância.")
    gw_p_columns = [
        "gw_abs_vs_ar12_p_two_sided",
        "gw_abs_vs_ar12_p_chen_liu_better",
        "gw_abs_vs_csr_equal_p_two_sided",
        "gw_abs_vs_csr_equal_p_chen_liu_better",
    ]
    if metrics[gw_p_columns].isna().any().any():
        raise ValueError(f"{scenario}, h={horizon}: p-valor GW ausente.")
    if not (((metrics[gw_p_columns] >= 0) & (metrics[gw_p_columns] <= 1)).all().all()):
        raise ValueError(f"{scenario}, h={horizon}: p-valor GW fora de [0,1].")
    if not (metrics["gw_hac_lags"] == max(0, horizon - 1)).all():
        raise ValueError(f"{scenario}, h={horizon}: defasagem HAC do GW incorreta.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=SCENARIO_LABELS,
        action="append",
        help="Scenario to run; may be repeated. Default: all scenarios.",
    )
    args = parser.parse_args()
    selected = args.scenario or list(SCENARIO_LABELS)

    for scenario in selected:
        scenario_dir = RESULTS_ROOT / scenario
        metrics_path = scenario_dir / "metrics.csv"
        if not metrics_path.exists():
            print(f"Skipping {scenario}: {metrics_path} does not exist.")
            continue
        all_metrics = pd.read_csv(metrics_path)
        for horizon in sorted(all_metrics["horizon"].unique()):
            horizon = int(horizon)
            metrics = all_metrics.loc[all_metrics["horizon"] == horizon]
            validate_metrics(metrics, scenario, horizon)

            output_dir = REPORT_ROOT / scenario / f"h{horizon:02d}"
            output_dir.mkdir(parents=True, exist_ok=True)
            table = make_table(metrics, output_dir, scenario, horizon)
            make_gw_table(metrics, output_dir, scenario, horizon)
            make_graphs(
                scenario_dir / f"h{horizon:02d}" / "forecasts",
                output_dir,
                scenario,
                horizon,
            )
            print(f"\n{SCENARIO_LABELS[scenario]} — h={horizon} (Processadas {len(table)} séries)")

    print(f"\nRelatórios salvos em {REPORT_ROOT}")


if __name__ == "__main__":
    main()
