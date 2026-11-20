"""Download, transform, and document the five monthly TCC series."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = BASE_DIR / "dados_ufrgs.csv"
DEFAULT_RAW_OUTPUT = BASE_DIR / "data" / "raw_ipeadata.csv"
DEFAULT_PROVENANCE = BASE_DIR / "data" / "provenance.json"
SAMPLE_START = "1996-01-01"
API_TEMPLATE = (
    "https://www.ipeadata.gov.br/api/odata4/"
    "ValoresSerie(SERCODIGO='{source_code}')"
)

# Output names remain equal to Research_UFRGS and the article. Ipeadata retired
# the old ANBIMA code and now publishes that monthly Ibovespa-return concept as
# GM12_IBVSP12.
SERIES_SOURCES = {
    "ANBIMA12_IBVSP12": {"source_code": "GM12_IBVSP12", "transformation": 1},
    "BM12_DEVM12": {"source_code": "BM12_DEVM12", "transformation": 5},
    "PRECOS12_INPC12": {"source_code": "PRECOS12_INPC12", "transformation": 5},
    "PRECOS12_IPCATC12": {"source_code": "PRECOS12_IPCATC12", "transformation": 1},
    "SEADE12_TDAGSP12": {"source_code": "SEADE12_TDAGSP12", "transformation": 5},
}


def apply_transformation(series: pd.Series, transformation: int) -> pd.Series:
    """Replicate Research_UFRGS::transform_singlestep()."""
    if transformation == 1:
        return series.copy()
    if transformation == 2:
        return series.diff()
    if transformation == 3:
        return series.diff().diff()

    positive_series = series.where(series > 0)
    if transformation == 4:
        return np.log(positive_series)
    if transformation == 5:
        return np.log(positive_series).diff()
    if transformation == 6:
        return np.log(positive_series).diff().diff()
    if transformation == 7:
        return series.pct_change(fill_method=None)
    raise ValueError(f"Unknown transformation code: {transformation}")


def download_rows(source_code: str, cache_dir: Path | None = None) -> list[dict]:
    """Read an optional cached API response or download it from Ipeadata."""
    cache_path = None if cache_dir is None else cache_dir / f"{source_code}.json"
    if cache_path is not None and cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        url = API_TEMPLATE.format(source_code=source_code)
        request = urllib.request.Request(url, headers={"User-Agent": "tcc-forecast/1.0"})
        with urllib.request.urlopen(request, timeout=180) as response:
            payload = json.load(response)
    return payload.get("value", [])


def rows_to_series(rows: list[dict], source_code: str) -> pd.Series:
    """Convert an Ipeadata response to a unique, sorted monthly series."""
    observations = []
    for row in rows:
        if row.get("VALVALOR") is None:
            continue
        observations.append((pd.Timestamp(row["VALDATA"][:10]), float(row["VALVALOR"])))
    if not observations:
        raise ValueError(f"Ipeadata returned no observations for {source_code}.")

    series = pd.Series(dict(observations), name=source_code).sort_index()
    if series.index.has_duplicates:
        raise ValueError(f"Duplicate dates found for {source_code}.")
    if not (series.index.day == 1).all():
        raise ValueError(f"Non-monthly dates found for {source_code}.")
    return series


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_OUTPUT)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory containing cached <Ipeadata code>.json responses.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    retrieved_at = datetime.now(timezone.utc).isoformat()
    raw_frames = []
    transformed = {}
    coverage = {}

    for output_code, config in SERIES_SOURCES.items():
        source_code = config["source_code"]
        raw_series = rows_to_series(
            download_rows(source_code, args.cache_dir), source_code
        )
        raw_frames.append(pd.DataFrame({
            "output_code": output_code,
            "source_code": source_code,
            "data": raw_series.index,
            "valor_original": raw_series.to_numpy(),
        }))
        transformed[output_code] = apply_transformation(
            raw_series, config["transformation"]
        ).loc[SAMPLE_START:]
        coverage[output_code] = {
            "source_code": source_code,
            "transformation": config["transformation"],
            "raw_start": raw_series.index.min().date().isoformat(),
            "raw_end": raw_series.index.max().date().isoformat(),
            "observations": int(raw_series.notna().sum()),
        }

    raw = pd.concat(raw_frames, ignore_index=True).sort_values(
        ["output_code", "data"]
    )
    dataset = pd.DataFrame(transformed).sort_index()
    full_index = pd.date_range(SAMPLE_START, dataset.index.max(), freq="MS")
    dataset = dataset.reindex(full_index)
    dataset.index.name = "data"

    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.raw_output, index=False)
    dataset.to_csv(args.output, index=True)

    complete_dates = dataset.dropna().index
    provenance = {
        "retrieved_at_utc": retrieved_at,
        "api": "https://www.ipeadata.gov.br/api/odata4/",
        "sample_start": SAMPLE_START,
        "latest_complete_month_all_five": (
            complete_dates.max().date().isoformat() if len(complete_dates) else None
        ),
        "series": coverage,
        "note": (
            "SEADE12_TDAGSP12 is inactive and ends in 2019-06. "
            "GM12_IBVSP12 is the active Ipeadata successor used for the article's "
            "ANBIMA12_IBVSP12 output column."
        ),
    }
    args.provenance.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Saved {dataset.shape[0]} rows and {dataset.shape[1]} series to "
        f"{args.output.resolve()}"
    )
    print(f"Latest complete month across all five: {provenance['latest_complete_month_all_five']}")


if __name__ == "__main__":
    main()
