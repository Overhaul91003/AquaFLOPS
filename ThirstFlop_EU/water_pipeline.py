"""Multi-city operational water-consumption pipeline for the OpenDC study.

Study configuration:
    Locations: Amsterdam, Brussels, Dublin, Frankfurt, Helsinki, Milan, Paris,
               Sofia and Vienna
    Weather: ERA5-Land 2023, hourly, UTC
    Direct cooling model: Sen Gupta et al. (2024), Fixed Approach
    OpenDC runs: Workload-specific experiments, scenario 0, seed 0

Important modelling boundaries:
    * OpenDC host cumulative energy is aggregated once and used as IT energy.
      Datacenter cumulative energy is used only as an independent cross-check.
    * The weather WUE is joined to each energy interval using the interval's
      START timestamp (interval-start alignment).
    * The Fixed Approach equation is only evaluated for Tw >= 30 F. Out-of-
      domain hours remain NaN for direct WUE/direct water; they are not set to
      zero or extrapolated.
    * The final OpenDC interval is shorter than one hour. Its actual measured
      interval duration and energy are retained.
    * Direct cooling calculation assumes 1 kWh of IT electricity is
      approximately 1 kWh of heat to dissipate. This is an explicit modelling
      assumption, not a measured OpenDC heat-flow value.
    * PUE and EWIF are fixed country/region benchmark factors for each city;
      they are not hourly measurements or properties of this simulated site.
    * Where a source reports a regional electricity-water factor rather than a
      country-specific factor, that regional proxy is explicitly documented.
    * Bulgaria uses its reported national PUE benchmark (1.46).
      The European Commission marks this value as having fewer than
      three reporting data centres, so it should be interpreted cautiously.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiment_config import (
    WORKLOAD_NAME,
    WORKLOAD_SLUG,
    EXPERIMENT_NAME,
    SCENARIOS,
    RUN_GROUP,
    FAILURE_MODEL,
    FAILURE_LABEL,
)


# ============================================================
# 1. PATHS AND RUN CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent

SEED = 0
YEAR = 2023

# OpenDC simulation output for the selected workload and condition.
RUN_DIR = (
    ROOT
    / "output-generator-test"
    / RUN_GROUP
    / EXPERIMENT_NAME
)

WEATHER_YEAR_DIR = SCRIPT_DIR / "weather_data" / str(YEAR)
WUE_VALUES_DIR = WEATHER_YEAR_DIR / "WUE_Values"

# Separate results by failure condition.
RESULTS_DIR = SCRIPT_DIR / "results" / RUN_GROUP

HOURLY_RESULTS_DIR = (
    RESULTS_DIR / "HourlyCSV" / WORKLOAD_NAME
)

DAILY_RESULTS_DIR = (
    RESULTS_DIR / "DailyCSV" / WORKLOAD_NAME
)

ANNUAL_RESULTS_DIR = (
    RESULTS_DIR / "AnnualCSV" / WORKLOAD_NAME
)

for output_dir in (
    HOURLY_RESULTS_DIR,
    DAILY_RESULTS_DIR,
    ANNUAL_RESULTS_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)

MS_PER_HOUR = 3_600_000
JOULES_PER_KWH = 3_600_000.0

# Numerical tolerance for comparing float32 cumulative-energy outputs.
# The observed maximum difference was 4,096 J against ~3.6e10-4.7e10 J.
HOST_DC_ENERGY_REL_TOL = 1e-6


# ============================================================
# 2. MODEL CONSTANTS AND COUNTRY INPUTS
# ============================================================

DIRECT_WUE_MODEL = "Sen Gupta et al. (2024) - Fixed Approach"
FIXED_APPROACH_MIN_TW_F = 30.0
COOLING_TOWER_EFFICIENCY_LAMBDA = 1.0

# Fixed national / regional benchmark factors.
#
# PUE:
#   European Commission, "Report on the energy efficiency of data centres
#   in the EU", COM(2026) 500 final, Section 2.2.1, Figure 2, p. 7.
#   Figure 2 reports national average PUE values calculated using validated
#   data from the first reporting period (May–September 2024).
#   Under Article 3 of Commission Delegated Regulation (EU) 2024/1364,
#   reported KPIs cover the calendar year immediately preceding the
#   reporting year. Therefore, the first reporting cycle corresponds
#   to calendar-year 2023 data.
#   National PUE averages are weighted by each facility's total energy
#   consumption. A total of 681 data centres reported PUE values deemed
#   reliable. Bulgaria's reported value (1.46) is marked as having fewer
#   than three reporting data centres, so it should be interpreted with
#   caution.
#   These are country-level reporting-scheme benchmarks, not measurements
#   of this OpenDC simulated facility.
#
#   Supporting reference: European Commission, "Assessment of the energy
#   performance and sustainability of data centres in EU – First Technical
#   Report" (July 2025), Figure 6, p. 34. This earlier figure presents
#   the national PUE benchmarks for the countries included in that report.
#
#   Sources:
#     COM(2026) 500 final:
#       https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52026DC0500
#
# # EWIF:
#   Source-specific EWF coefficients are based on the ThirstyFLOPS paper,
#   Figure 5. The 2023 country electricity-generation mix is obtained from
#   Ember Yearly Electricity Data.
#
#   Country EWIF is calculated as a generation-weighted average:
#
#       EWIF_c = sum(G_c,s * EWF_s) / G_c,total
#
#   Ember's Other fossil and Other renewables categories are approximated
#   using oil and geothermal coefficients, respectively.
#
#   The resulting annual EWIF (L/kWh) uses each country's domestic
#   generation mix and remains fixed across all hourly intervals.
#   References: ThirstyFLOPS, Figure 5; Ember Yearly Electricity Data (2023).
#
# All PUE and EWIF values below are constants across the 2023 hourly series.
LOCATION_CONFIGS: dict[str, dict[str, Any]] = {
    "Amsterdam": {
        "country": "Netherlands",
        "weather_file": WUE_VALUES_DIR / f"amsterdam_{YEAR}_fixed_approach_wue.csv",
        "latitude": 52.4,
        "longitude": 4.9,
        "pue": 1.39,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 0.744955,
          "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Brussels": {
        "country": "Belgium",
        "weather_file": WUE_VALUES_DIR / f"brussels_{YEAR}_fixed_approach_wue.csv",
        "latitude": 50.9,
        "longitude": 4.4,
        "pue": 1.15,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 1.485840,
          "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Dublin": {
        "country": "Ireland",
        "weather_file": WUE_VALUES_DIR / f"dublin_{YEAR}_fixed_approach_wue.csv",
        "latitude": 53.3,
        "longitude": -6.3,
        "pue": 1.18,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 1.131969,
        "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Frankfurt": {
        "country": "Germany",
        "weather_file": WUE_VALUES_DIR / f"frankfurt_{YEAR}_fixed_approach_wue.csv",
        "latitude": 50.1,
        "longitude": 8.7,
        "pue": 1.39,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 1.474882,
        "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Helsinki": {
        "country": "Finland",
        "weather_file": WUE_VALUES_DIR / f"helsinki_{YEAR}_fixed_approach_wue.csv",
        "latitude": 60.2,
        "longitude": 24.9,
        "pue": 1.17,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 4.519390,
        "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Milan": {
        "country": "Italy",
        "weather_file": WUE_VALUES_DIR / f"milan_{YEAR}_fixed_approach_wue.csv",
        "latitude": 45.5,
        "longitude": 9.2,
        "pue": 1.46,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 3.464702,
        "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Paris": {
        "country": "France",
        "weather_file": WUE_VALUES_DIR / f"paris_{YEAR}_fixed_approach_wue.csv",
        "latitude": 48.9,
        "longitude": 2.4,
        "pue": 1.55,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 3.654173,
        "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Sofia": {
        "country": "Bulgaria",
        "weather_file": WUE_VALUES_DIR / f"sofia_{YEAR}_fixed_approach_wue.csv",
        "latitude": 42.7,
        "longitude": 23.3,
        "pue": 1.46,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 2.913376,
        "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
    "Vienna": {
        "country": "Austria",
        "weather_file": WUE_VALUES_DIR / f"vienna_{YEAR}_fixed_approach_wue.csv",
        "latitude": 48.2,
        "longitude": 16.4,
        "pue": 1.50,
        "pue_source": (
            "European Commission (2026), COM(2026) 500 final, "
            "Section 2.2.1, Figure 2, p. 7; first reporting period "
            "(May–September 2024). National average PUE values are "
            "weighted by each facility's total energy consumption. "
            "681 data centres reported PUE values deemed reliable overall. "
            "Benchmark, not facility-specific."
        ),
        "ewif_l_per_kwh": 10.011195,
        "ewif_source": (
            "Generation-weighted country-specific EWIF calculated using "
            "source-specific EWF coefficients based on ThirstyFLOPS (Figure 5) "
            "and 2023 electricity-generation data from Ember Yearly Electricity Data."
        ),
    },
}


# ============================================================
# 3. SMALL VALIDATION / METADATA HELPERS
# ============================================================


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def read_start_time_utc(base_dir: Path) -> pd.Timestamp:
    """Read the authoritative simulation start time from OpenDC metadata."""
    metadata_file = base_dir / "meta" / "simulation.parquet"
    require_file(metadata_file, "OpenDC simulation metadata")

    metadata = pd.read_parquet(metadata_file)
    if metadata.empty or "start_time" not in metadata.columns:
        raise ValueError(f"Invalid simulation metadata: {metadata_file}")

    start_ms = int(metadata["start_time"].iloc[0])
    return pd.to_datetime(start_ms, unit="ms", utc=True)


def read_scenario_name(base_dir: Path, scenario: int) -> str:
    """Use metadata name when available, otherwise the known scenario label."""
    metadata_file = base_dir / "meta" / "dataCenter.parquet"
    if metadata_file.is_file():
        try:
            metadata = pd.read_parquet(metadata_file)
            if (
                not metadata.empty
                and "data_center_name" in metadata.columns
            ):
                value = metadata["data_center_name"].iloc[0]
                if pd.notna(value) and str(value).strip():
                    return str(value)
        except Exception:
            # The scenario mapping below is an explicit fallback.
            pass

    return {
        0: "Scenario 0 - Linear power model",
        1: "Scenario 1 - Sqrt power model",
    }.get(scenario, f"Scenario {scenario}")


def parse_bool_column(series: pd.Series) -> pd.Series:
    """Read a Boolean CSV column robustly across pandas versions."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def load_weather_wue(location_name: str, config: dict[str, Any]) -> pd.DataFrame:
    """Load and validate hourly weather-derived WUE for one location."""
    weather_file = Path(config["weather_file"])
    require_file(weather_file, f"{location_name} processed weather/WUE CSV")

    weather = pd.read_csv(weather_file)

    required_columns = {
        "timestamp_utc",
        "latitude",
        "longitude",
        "air_temperature_c",
        "dewpoint_temperature_c",
        "relative_humidity_pct",
        "wet_bulb_temperature_c",
        "wet_bulb_temperature_f",
        "fixed_approach_wue_l_per_kwh",
        "fixed_approach_domain_valid",
        "cooling_tower_efficiency_lambda",
    }
    missing = required_columns.difference(weather.columns)
    if missing:
        raise ValueError(
            f"{location_name} weather/WUE file is missing columns: "
            f"{sorted(missing)}"
        )

    numeric_weather_columns = [
        "air_temperature_c",
        "dewpoint_temperature_c",
        "relative_humidity_pct",
        "latitude",
        "longitude",
        "wet_bulb_temperature_c",
        "wet_bulb_temperature_f",
    ]
    for column in numeric_weather_columns:
        weather[column] = pd.to_numeric(weather[column], errors="coerce")
        if weather[column].isna().any():
            raise ValueError(
                f"{location_name} has missing/non-numeric values in {column}."
            )

    for coordinate in ("latitude", "longitude"):
        if weather[coordinate].nunique(dropna=False) != 1:
            raise ValueError(
                f"{location_name} WUE file contains multiple {coordinate} values."
            )
        expected_coordinate = float(config[coordinate])
        actual_coordinate = float(weather[coordinate].iloc[0])
        if not np.isclose(actual_coordinate, expected_coordinate, atol=1e-6):
            raise ValueError(
                f"{location_name} {coordinate} mismatch: expected "
                f"{expected_coordinate}, found {actual_coordinate}."
            )

    weather["timestamp_utc"] = pd.to_datetime(
        weather["timestamp_utc"], utc=True, errors="raise"
    )

    if weather["timestamp_utc"].isna().any():
        raise ValueError(f"{location_name} weather has missing timestamps.")
    if weather["timestamp_utc"].duplicated().any():
        raise ValueError(f"{location_name} weather has duplicate timestamps.")

    expected_times = pd.date_range(
        start=f"{YEAR}-01-01 00:00:00",
        periods=8760,
        freq="h",
        tz="UTC",
    )
    actual_times = pd.DatetimeIndex(weather["timestamp_utc"])
    if not actual_times.equals(expected_times):
        raise ValueError(
            f"{location_name} weather timestamps do not exactly cover "
            f"the 8,760 expected hourly UTC timestamps in {YEAR}."
        )

    weather["fixed_approach_domain_valid"] = parse_bool_column(
        weather["fixed_approach_domain_valid"]
    )
    weather["fixed_approach_wue_l_per_kwh"] = pd.to_numeric(
        weather["fixed_approach_wue_l_per_kwh"], errors="coerce"
    )

    lambda_values = pd.to_numeric(
        weather["cooling_tower_efficiency_lambda"], errors="coerce"
    ).dropna().unique()
    if len(lambda_values) != 1 or not np.isclose(
        float(lambda_values[0]), COOLING_TOWER_EFFICIENCY_LAMBDA
    ):
        raise ValueError(
            "Unexpected cooling-tower lambda in processed WUE file. "
            f"Expected {COOLING_TOWER_EFFICIENCY_LAMBDA}; found {lambda_values}."
        )

    domain_mask = weather["fixed_approach_domain_valid"]
    wue_values = weather["fixed_approach_wue_l_per_kwh"]

    if wue_values.loc[domain_mask].isna().any():
        raise ValueError("Missing WUE values inside the Fixed Approach domain.")
    if wue_values.loc[domain_mask].le(0).any():
        raise ValueError("Non-positive WUE found inside the model domain.")
    if wue_values.loc[~domain_mask].notna().any():
        raise ValueError(
            "Out-of-domain WUE values must remain missing (NaN), not imputed."
        )

    wet_bulb_f = pd.to_numeric(
        weather["wet_bulb_temperature_f"], errors="coerce"
    )
    expected_domain = wet_bulb_f >= FIXED_APPROACH_MIN_TW_F
    if not expected_domain.equals(domain_mask):
        raise ValueError(
            "WUE domain flags do not agree with the 30 F Fixed Approach limit."
        )

    selected_columns = [
        "timestamp_utc",
        "latitude",
        "longitude",
        "air_temperature_c",
        "dewpoint_temperature_c",
        "relative_humidity_pct",
        "wet_bulb_temperature_c",
        "wet_bulb_temperature_f",
        "fixed_approach_wue_l_per_kwh",
        "fixed_approach_domain_valid",
    ]
    return weather[selected_columns].copy()


def load_completed_tasks(base_dir: Path) -> float:
    """Read completed task count when the service output exposes it."""
    service_file = base_dir / "service.parquet"
    if not service_file.is_file():
        return float("nan")

    service = pd.read_parquet(service_file)
    if service.empty or "tasks_completed" not in service.columns:
        return float("nan")

    if "timestamp" in service.columns:
        service = service.sort_values("timestamp")

    value = pd.to_numeric(service["tasks_completed"], errors="coerce").dropna()
    return float(value.iloc[-1]) if not value.empty else float("nan")


# ============================================================
# 4. OPEN DC INTERVAL-ENERGY EXTRACTION AND CROSS-CHECK
# ============================================================


def build_opendc_energy_intervals(
    base_dir: Path,
    scenario: int,
) -> tuple[pd.DataFrame, str, float]:
    """Aggregate host energy, cross-check with datacenter, and form intervals."""
    host_file = base_dir / "host.parquet"
    dc_file = base_dir / "dataCenter.parquet"
    require_file(host_file, "OpenDC host.parquet")
    require_file(dc_file, "OpenDC dataCenter.parquet")

    host = pd.read_parquet(host_file)
    dc = pd.read_parquet(dc_file)

    required_host = {"timestamp", "host_id", "energy_usage", "power_draw"}
    required_dc = {"timestamp", "energy_usage"}
    if not required_host.issubset(host.columns):
        raise ValueError(
            f"host.parquet missing columns: {sorted(required_host - set(host.columns))}"
        )
    if not required_dc.issubset(dc.columns):
        raise ValueError(
            f"dataCenter.parquet missing columns: {sorted(required_dc - set(dc.columns))}"
        )
    if host.empty or dc.empty:
        raise ValueError(f"Scenario {scenario} has empty energy output.")

        # OpenDC can emit multiple state snapshots for the same entity
    # at an identical timestamp, particularly at simulation termination.
    # Validate that cumulative energy is identical across those snapshots
    # before retaining the last state update.

    if "data_center_id" not in dc.columns:
        raise ValueError(
            "dataCenter.parquet is missing data_center_id."
        )

    host_keys = ["host_id", "timestamp"]
    dc_keys = ["data_center_id", "timestamp"]

    for label, frame, keys in [
        ("host", host, host_keys),
        ("datacenter", dc, dc_keys),
    ]:
        duplicate_mask = frame.duplicated(
            subset=keys,
            keep=False,
        )

        duplicate_energy_counts = (
            frame.loc[duplicate_mask]
            .groupby(keys)["energy_usage"]
            .nunique(dropna=False)
        )

        if duplicate_energy_counts.gt(1).any():
            raise ValueError(
                f"Duplicate {label} snapshots have different cumulative "
                f"energy values in scenario {scenario}."
            )

    host_duplicates_removed = int(
        host.duplicated(subset=host_keys).sum()
    )

    dc_duplicates_removed = int(
        dc.duplicated(subset=dc_keys).sum()
    )

    # Sort stably by timestamp so the original ordering of snapshots
    # at equal timestamps is preserved. Keep the final state update.
    host = (
        host.sort_values("timestamp", kind="stable")
        .drop_duplicates(subset=host_keys, keep="last")
        .reset_index(drop=True)
    )

    dc = (
        dc.sort_values("timestamp", kind="stable")
        .drop_duplicates(subset=dc_keys, keep="last")
        .reset_index(drop=True)
    )

    print("\nDUPLICATE SNAPSHOT HANDLING")
    print(f"Host snapshots removed:       {host_duplicates_removed}")
    print(f"Datacenter snapshots removed: {dc_duplicates_removed}")

    # One cumulative host-energy counter per host; aggregate hosts ONCE.
    host_counts = host.groupby("timestamp")["host_id"].nunique()
    expected_host_count = int(host["host_id"].nunique())
    if expected_host_count != 4:
        raise ValueError(
            f"Expected 4 hosts in scenario {scenario}, found {expected_host_count}."
        )
    if not host_counts.eq(expected_host_count).all():
        raise ValueError(
            f"Not all scenario {scenario} timestamps contain all hosts."
        )

    host_agg = (
        host.groupby("timestamp", as_index=False)
        .agg(
            host_cumulative_energy_j=("energy_usage", "sum"),
            host_power_draw_w=("power_draw", "sum"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Datacenter energy is an independent consistency check, not added to
    # host energy. Group by timestamp in case a run has multiple DC ids.
    dc_agg = (
        dc.groupby("timestamp", as_index=False)
        .agg(datacenter_cumulative_energy_j=("energy_usage", "sum"))
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    comparison = host_agg[
        ["timestamp", "host_cumulative_energy_j"]
    ].merge(
        dc_agg,
        on="timestamp",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not comparison["_merge"].eq("both").all():
        raise ValueError(
            f"Host/datacenter timestamp sets differ in scenario {scenario}."
        )

    comparison = comparison.drop(columns="_merge")
    comparison["absolute_difference_j"] = (
        comparison["host_cumulative_energy_j"]
        - comparison["datacenter_cumulative_energy_j"]
    ).abs()

    reference_energy = max(
        float(comparison["datacenter_cumulative_energy_j"].abs().max()), 1.0
    )
    max_abs_difference_j = float(
        comparison["absolute_difference_j"].max()
    )
    relative_difference = max_abs_difference_j / reference_energy

    print("\nENERGY CONSISTENCY CHECK")
    print(f"Final host energy:       {host_agg['host_cumulative_energy_j'].iloc[-1]:,.2f} J")
    print(f"Final datacenter energy: {dc_agg['datacenter_cumulative_energy_j'].iloc[-1]:,.2f} J")
    print(f"Maximum absolute difference: {max_abs_difference_j:,.2f} J")
    print(f"Maximum relative difference: {relative_difference:.3e}")

    if relative_difference > HOST_DC_ENERGY_REL_TOL:
        raise ValueError(
            f"Host/datacenter energy mismatch is too large in scenario {scenario}: "
            f"relative difference {relative_difference:.3e}."
        )

    # Use host aggregation as the IT-energy series; DC values are only a check.
    intervals = host_agg.rename(
        columns={
            "host_cumulative_energy_j": "cumulative_energy_j",
            "host_power_draw_w": "power_draw_w_at_interval_end",
        }
    ).copy()

    timestamps_ms = pd.to_numeric(intervals["timestamp"], errors="raise")
    if timestamps_ms.duplicated().any() or not timestamps_ms.is_monotonic_increasing:
        raise ValueError(f"OpenDC timestamps are duplicated or unordered in scenario {scenario}.")

    # Every energy record is the cumulative value at an interval END.
    # The first interval starts at simulation-relative t=0.
    previous_timestamp_ms = timestamps_ms.shift(1).fillna(0)
    intervals["interval_start_ms"] = previous_timestamp_ms
    intervals["interval_end_ms"] = timestamps_ms
    intervals["interval_duration_ms"] = (
        intervals["interval_end_ms"] - intervals["interval_start_ms"]
    )

    intervals["interval_energy_j"] = (
        intervals["cumulative_energy_j"].diff()
    )
    intervals.loc[intervals.index[0], "interval_energy_j"] = (
        intervals["cumulative_energy_j"].iloc[0]
    )

    if intervals["interval_duration_ms"].le(0).any():
        raise ValueError(f"Non-positive interval duration in scenario {scenario}.")
    if intervals["interval_energy_j"].isna().any():
        raise ValueError(f"Missing interval energy in scenario {scenario}.")
    if intervals["interval_energy_j"].lt(0).any():
        raise ValueError(f"Negative interval energy in scenario {scenario}.")

    intervals["interval_duration_hours"] = (
        intervals["interval_duration_ms"] / MS_PER_HOUR
    )
    intervals["E_IT_kwh"] = (
        intervals["interval_energy_j"] / JOULES_PER_KWH
    )
    intervals["P_IT_kw"] = (
        intervals["power_draw_w_at_interval_end"] / 1000.0
    )
    intervals["average_interval_power_kw"] = (
        intervals["E_IT_kwh"] / intervals["interval_duration_hours"]
    )

    start_time_utc = read_start_time_utc(base_dir)
    intervals["interval_start_utc"] = (
        start_time_utc
        + pd.to_timedelta(intervals["interval_start_ms"], unit="ms")
    )
    intervals["interval_end_utc"] = (
        start_time_utc
        + pd.to_timedelta(intervals["interval_end_ms"], unit="ms")
    )

        # Exclude post-year task-drain intervals from annual water calculations.
    # Keep the interval ending exactly at 2024-01-01 00:00 UTC:
    # this contains the final hour of 2023.
    year_end_utc = pd.Timestamp(
        year=YEAR + 1,
        month=1,
        day=1,
        tz="UTC",
    )

    post_year_mask = intervals["interval_end_utc"] > year_end_utc
    post_year_intervals_removed = int(post_year_mask.sum())

    intervals = intervals.loc[~post_year_mask].copy()

    print(
        f"Post-{YEAR} task-drain intervals excluded: "
        f"{post_year_intervals_removed}"
    )

    # Explicitly label the energy interval by its START for weather matching.
    intervals["datetime"] = intervals["interval_start_utc"]
    intervals["date_utc"] = intervals["interval_start_utc"].dt.date

    if len(intervals) != 8760:
        raise ValueError(
            f"Expected 8,760 energy intervals in scenario {scenario}, "
            f"found {len(intervals)}."
        )

    expected_interval_starts = pd.date_range(
        start=f"{YEAR}-01-01 00:00:00",
        periods=8760,
        freq="h",
        tz="UTC",
    )
    if not pd.DatetimeIndex(intervals["interval_start_utc"]).equals(
        expected_interval_starts
    ):
        raise ValueError(
            f"Scenario {scenario} interval starts do not exactly match the "
            f"expected 2023 hourly UTC grid."
        )

    return intervals, start_time_utc.isoformat(), max_abs_difference_j


# ============================================================
# 5. JOIN WEATHER AND CALCULATE WATER
# ============================================================


def process_location_scenario(
    location_name: str,
    config: dict[str, Any],
    scenario: int,
) -> dict[str, Any]:
    """Integrate one location's weather/WUE with one OpenDC scenario."""
    base_dir = (
        RUN_DIR
        / "raw-output"
        / str(scenario)
        / f"seed={SEED}"
    )
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Missing OpenDC scenario directory: {base_dir}")

    scenario_name = read_scenario_name(base_dir, scenario)
    intervals, simulation_start, max_energy_diff_j = (
        build_opendc_energy_intervals(base_dir, scenario)
    )
    completed_tasks = load_completed_tasks(base_dir)
    weather = load_weather_wue(location_name, config)

    # Rename weather timestamp to the interval start and join one-to-one.
    weather = weather.rename(
        columns={"timestamp_utc": "interval_start_utc"}
    )
    merged = intervals.merge(
        weather,
        on="interval_start_utc",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        missing_count = int((merged["_merge"] != "both").sum())
        raise ValueError(
            f"{missing_count} OpenDC intervals did not match weather for {location_name}."
        )
    merged = merged.drop(columns="_merge")

    valid_wue = (
        merged["fixed_approach_domain_valid"].astype(bool)
        & merged["fixed_approach_wue_l_per_kwh"].notna()
    )
    invalid_wue = ~valid_wue

    # The 2024 direct WUE model is per kWh of heat dissipated. For this pilot,
    # use IT energy as a heat-load proxy (1 kWh IT energy ~= 1 kWh heat).
    merged["E_heat_equivalent_kwh"] = merged["E_IT_kwh"]
    merged["w_direct_l"] = np.nan
    merged.loc[valid_wue, "w_direct_l"] = (
        merged.loc[valid_wue, "E_heat_equivalent_kwh"]
        * merged.loc[valid_wue, "fixed_approach_wue_l_per_kwh"]
    )

    # Indirect water is based on facility electricity (PUE * IT energy).
    pue = float(config["pue"])
    ewif = float(config["ewif_l_per_kwh"])
    if pue < 1.0:
        raise ValueError(f"PUE must be >= 1.0; got {pue} for {location_name}.")
    if ewif < 0:
        raise ValueError(f"EWIF cannot be negative; got {ewif} for {location_name}.")

    merged["city"] = location_name
    merged["country"] = config["country"]
    merged["PUE"] = pue
    merged["EWIF_l_per_kwh"] = ewif
    merged["facility_energy_kwh_estimated"] = merged["E_IT_kwh"] * pue
    merged["w_indirect_l"] = (
        merged["facility_energy_kwh_estimated"] * ewif
    )

    # Do NOT label this a full-year total: direct WUE is outside its stated
    # domain in some hours. Total water is reported only for WUE-supported hours.
    merged["w_total_supported_domain_l"] = np.nan
    merged.loc[valid_wue, "w_total_supported_domain_l"] = (
        merged.loc[valid_wue, "w_direct_l"]
        + merged.loc[valid_wue, "w_indirect_l"]
    )
    merged["direct_wue_domain_status"] = np.where(
        valid_wue,
        "within_fixed_approach_domain",
        "below_30F_or_wue_unavailable",
    )

    total_energy_kwh = float(merged["E_IT_kwh"].sum())
    supported_energy_kwh = float(merged.loc[valid_wue, "E_IT_kwh"].sum())
    unsupported_energy_kwh = float(merged.loc[invalid_wue, "E_IT_kwh"].sum())
    supported_hours = int(valid_wue.sum())
    unsupported_hours = int(invalid_wue.sum())

    direct_supported_l = float(merged.loc[valid_wue, "w_direct_l"].sum())
    indirect_full_year_l = float(merged["w_indirect_l"].sum())
    indirect_supported_l = float(merged.loc[valid_wue, "w_indirect_l"].sum())
    # Sum unsupported intervals directly instead of subtracting two large
    # aggregates. This avoids avoidable floating-point cancellation/rounding.
    indirect_unsupported_l = float(merged.loc[invalid_wue, "w_indirect_l"].sum())
    total_supported_l = float(
        merged.loc[valid_wue, "w_total_supported_domain_l"].sum()
    )

    energy_coverage_pct = (
        supported_energy_kwh / total_energy_kwh * 100.0
        if total_energy_kwh > 0 else float("nan")
    )
    hour_coverage_pct = supported_hours / len(merged) * 100.0

    # --------------------------------------------------------
    # Daily aggregation. Dates are UTC calendar dates because both the
    # OpenDC timeline and ERA5 weather are aligned in UTC.
    # --------------------------------------------------------
    # Helper columns make the supported / unsupported accounting explicit.
    merged["_supported_energy_kwh"] = merged["E_IT_kwh"].where(valid_wue, 0.0)
    merged["_out_of_domain_energy_kwh"] = merged["E_IT_kwh"].where(~valid_wue, 0.0)
    merged["_indirect_water_supported_hours_l"] = merged["w_indirect_l"].where(
        valid_wue, np.nan
    )
    merged["_indirect_water_out_of_domain_hours_l"] = merged["w_indirect_l"].where(
        invalid_wue, 0.0
    )

    grouped = merged.groupby("date_utc", sort=True)
    daily = grouped.agg(
        interval_count=("E_IT_kwh", "size"),
        E_IT_kwh=("E_IT_kwh", "sum"),
        average_interval_power_kw=("average_interval_power_kw", "mean"),
        direct_wue_valid_hours=("fixed_approach_domain_valid", "sum"),
        indirect_water_full_day_l=("w_indirect_l", "sum"),
        supported_energy_kwh=("_supported_energy_kwh", "sum"),
        out_of_domain_energy_kwh=("_out_of_domain_energy_kwh", "sum"),
    )

    # min_count=1 keeps a day with no in-domain direct-WUE observations as NaN.
    daily["direct_wue_out_of_domain_hours"] = (
        daily["interval_count"] - daily["direct_wue_valid_hours"]
    )
    daily["direct_water_supported_hours_l"] = grouped["w_direct_l"].sum(
        min_count=1
    )
    daily["indirect_water_supported_hours_l"] = grouped[
        "_indirect_water_supported_hours_l"
    ].sum(min_count=1)
    daily["indirect_water_out_of_domain_hours_l"] = grouped[
        "_indirect_water_out_of_domain_hours_l"
    ].sum()
    daily["total_water_supported_hours_l"] = grouped[
        "w_total_supported_domain_l"
    ].sum(min_count=1)
    daily = daily.reset_index()
    daily.insert(0, "city", location_name)
    daily.insert(1, "country", config["country"])

    # --------------------------------------------------------
    # Save hourly and daily outputs
    # --------------------------------------------------------
    scenario_slug = f"scenario_{scenario}"
    location_slug = location_name.lower().replace(" ", "_")

    hourly_output = HOURLY_RESULTS_DIR / (
        f"hourly_water_{scenario_slug}_{WORKLOAD_SLUG}_{location_slug}.csv"
    )

    daily_output = DAILY_RESULTS_DIR / (
        f"daily_water_{scenario_slug}_{WORKLOAD_SLUG}_{location_slug}.csv"
    )

    hourly_columns = [
        "city",
        "country",
        "datetime",
        "interval_start_utc",
        "interval_end_utc",
        "interval_duration_hours",
        "date_utc",
        "latitude",
        "longitude",
        "E_IT_kwh",
        "E_heat_equivalent_kwh",
        "P_IT_kw",
        "average_interval_power_kw",
        "air_temperature_c",
        "dewpoint_temperature_c",
        "relative_humidity_pct",
        "wet_bulb_temperature_c",
        "wet_bulb_temperature_f",
        "fixed_approach_wue_l_per_kwh",
        "fixed_approach_domain_valid",
        "direct_wue_domain_status",
        "w_direct_l",
        "PUE",
        "EWIF_l_per_kwh",
        "facility_energy_kwh_estimated",
        "w_indirect_l",
        "w_total_supported_domain_l",
    ]

    merged[hourly_columns].to_csv(hourly_output, index=False)
    daily.to_csv(daily_output, index=False)

    # --------------------------------------------------------
    # Annual summary. Full-year indirect is shown separately from the
    # supported-hours total so the incomplete direct component is not hidden.
    # --------------------------------------------------------
    annual = {
        "experiment_name": EXPERIMENT_NAME,
        "failure_model": FAILURE_MODEL,
        "failure_label": FAILURE_LABEL,

        "year": YEAR,
        "scenario": scenario,
        "scenario_name": scenario_name,
        "location": location_name,
        "country": config["country"],
        "weather_reference_location": location_name,
        "weather_latitude": config["latitude"],
        "weather_longitude": config["longitude"],
        "simulation_start_utc": simulation_start,
        "completed_tasks": completed_tasks,
        "IT_energy_full_year_kwh": total_energy_kwh,
        "direct_wue_model": DIRECT_WUE_MODEL,
        "fixed_approach_minimum_wet_bulb_f": FIXED_APPROACH_MIN_TW_F,
        "cooling_tower_efficiency_lambda": COOLING_TOWER_EFFICIENCY_LAMBDA,
        "direct_wue_valid_hours": supported_hours,
        "direct_wue_out_of_domain_hours": unsupported_hours,
        "direct_wue_hour_coverage_pct": hour_coverage_pct,
        "direct_wue_supported_energy_kwh": supported_energy_kwh,
        "direct_wue_out_of_domain_energy_kwh": unsupported_energy_kwh,
        "direct_wue_energy_coverage_pct": energy_coverage_pct,
        "direct_water_supported_hours_l": direct_supported_l,
        "indirect_water_full_year_l": indirect_full_year_l,
        "indirect_water_supported_hours_l": indirect_supported_l,
        "indirect_water_out_of_domain_hours_l": indirect_unsupported_l,
        "total_water_supported_hours_l": total_supported_l,
        "PUE": pue,
        "PUE_source_note": config["pue_source"],
        "EWIF_l_per_kwh": ewif,
        "EWIF_source_note": config["ewif_source"],
        "benchmark_parameter_treatment": "Fixed across all 2023 hourly intervals",
        "heat_load_assumption": (
            "E_heat_equivalent_kwh = E_IT_kwh; 1 kWh IT electricity "
            "is approximated as 1 kWh heat to dissipate."
        ),
        "weather_energy_alignment": "interval-start UTC",
        "host_datacenter_max_abs_energy_difference_j": max_energy_diff_j,
    }

    print("\nINTEGRATED WATER RESULTS")
    print("-" * 65)
    print(f"City: {location_name} | Country: {config['country']}")
    print(f"Scenario: {scenario_name}")
    print(f"IT energy, full year: {total_energy_kwh:,.4f} kWh")
    print(
        f"Direct WUE coverage: {supported_hours:,}/{len(merged):,} hours "
        f"({hour_coverage_pct:.2f}%)"
    )
    print(f"IT energy in WUE-supported hours: {supported_energy_kwh:,.4f} kWh")
    print(f"IT energy outside WUE domain: {unsupported_energy_kwh:,.4f} kWh")
    print(f"Direct water, supported hours only: {direct_supported_l:,.2f} L")
    print(f"Indirect water, full year: {indirect_full_year_l:,.2f} L")
    print(f"Indirect water, supported hours: {indirect_supported_l:,.2f} L")
    print(f"Total water, supported hours only: {total_supported_l:,.2f} L")
    print(f"PUE benchmark proxy: {pue:.2f}")
    print(f"EWIF benchmark: {ewif:.2f} L/kWh")
    print(f"Hourly CSV: {hourly_output}")
    print(f"Daily CSV:  {daily_output}")

    return annual


# ============================================================
# 6. MAIN PIPELINE
# ============================================================


def main() -> None:
    start_clock = time.perf_counter()

    if not RUN_DIR.is_dir():
        raise FileNotFoundError(
            "Validated OpenDC run directory was not found. Expected: "
            f"{RUN_DIR}"
        )

    print("=" * 75)
    print("OPENDC + WEATHER-DRIVEN OPERATIONAL WATER PIPELINE")
    print("=" * 75)
    print(f"OpenDC run: {RUN_DIR}")
    print(f"Year: {YEAR}")
    print(f"Scenarios: {SCENARIOS}")
    print(f"Cities: {list(LOCATION_CONFIGS)}")
    print(f"WUE input folder: {WUE_VALUES_DIR}")
    print(f"Direct WUE model: {DIRECT_WUE_MODEL}")
    print(f"Weather-energy alignment: interval-start UTC")

    if len(LOCATION_CONFIGS) != 9:
        raise ValueError(
            f"Expected 9 configured cities, found {len(LOCATION_CONFIGS)}."
        )
    for city, config in LOCATION_CONFIGS.items():
        if float(config["pue"]) < 1.0 or float(config["ewif_l_per_kwh"]) < 0.0:
            raise ValueError(f"Invalid PUE/EWIF benchmark for {city}.")
        require_file(Path(config["weather_file"]), f"{city} WUE CSV")

    annual_results: list[dict[str, Any]] = []
    total_intervals_processed = 0

    for scenario in SCENARIOS:
        print("\n" + "=" * 75)
        print(f"PROCESSING SCENARIO {scenario}")
        print("=" * 75)

        for location_name, config in LOCATION_CONFIGS.items():
            result = process_location_scenario(
                location_name=location_name,
                config=config,
                scenario=scenario,
            )
            annual_results.append(result)
            total_intervals_processed += 8760

    summary = pd.DataFrame(annual_results)
    scenario_tag = "_".join(
    f"scenario_{scenario}" for scenario in SCENARIOS
    )

    summary_file = ANNUAL_RESULTS_DIR / (
        f"annual_water_summary_{scenario_tag}_{WORKLOAD_SLUG}.csv"
    )
    summary.to_csv(summary_file, index=False)

    print("\n" + "=" * 75)
    print("ANNUAL WATER SUMMARY")
    print("=" * 75)

    display_columns = [
        "scenario_name",
        "location",
        "country",
        "IT_energy_full_year_kwh",
        "direct_wue_hour_coverage_pct",
        "direct_water_supported_hours_l",
        "indirect_water_full_year_l",
        "total_water_supported_hours_l",
    ]
    print(summary[display_columns].to_string(index=False))

    elapsed = time.perf_counter() - start_clock
    throughput = (
        total_intervals_processed / elapsed if elapsed > 0 else float("nan")
    )

    print("\n" + "=" * 75)
    print("NFR2 THROUGHPUT")
    print("=" * 75)
    print(f"Processed scenarios: {len(SCENARIOS)}")
    print(f"Processed intervals: {total_intervals_processed:,}")
    print(f"Execution time: {elapsed:.3f} seconds")
    print(f"Throughput: {throughput:,.0f} intervals/second")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Hourly CSV directory: {HOURLY_RESULTS_DIR}")
    print(f"Daily CSV directory:  {DAILY_RESULTS_DIR}")
    print(f"Annual CSV directory: {ANNUAL_RESULTS_DIR}")
    print(f"Annual summary: {summary_file}")
    print("\nWATER PIPELINE COMPLETED SUCCESSFULLY!")
    print(
        "Reminder: total_water_supported_hours_l is not a full-year total "
        "because out-of-domain direct WUE hours remain unestimated."
    )


if __name__ == "__main__":
    main()

