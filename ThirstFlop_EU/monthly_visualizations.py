
"""
Monthly Water Consumption Animations
-------------------------------------
Reads daily water CSV outputs from water_pipeline.py,
aggregates them by month, and generates three GIF animations.

Currently configured for Scenario 0 (Linear power model).
"""

from pathlib import Path
import calendar

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from experiment_config import (
    WORKLOAD_NAME,
    WORKLOAD_SLUG,
    SCENARIOS,
    RUN_GROUP,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = SCRIPT_DIR / "results" / RUN_GROUP

# Workload-specific input and output directories
DAILY_RESULTS_DIR = (
    RESULTS_DIR / "DailyCSV" / WORKLOAD_NAME
)

CHARTS_DIR = (
    RESULTS_DIR / "Charts" / WORKLOAD_NAME
)

MONTHLY_DIR = (
    RESULTS_DIR / "MonthlyCSV" / WORKLOAD_NAME
)

# Create output folders if they do not exist
for output_dir in (
    CHARTS_DIR,
    MONTHLY_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DAILY CSV FILES
# ============================================================

def load_daily_data(scenario: int) -> pd.DataFrame:

    pattern = (
        f"daily_water_scenario_{scenario}_"
        f"{WORKLOAD_SLUG}_*.csv"
    )
    
    daily_files = sorted(DAILY_RESULTS_DIR.glob(pattern))

    if not daily_files:
        raise FileNotFoundError(
            f"No daily CSV files found for scenario {scenario} "
            f"in {DAILY_RESULTS_DIR}"
        )

    print(f"\nScenario {scenario}: Found {len(daily_files)} daily CSV files.")

    daily = pd.concat(
        [pd.read_csv(file) for file in daily_files],
        ignore_index=True
    )

    required_columns = {
        "date_utc",
        "country",
        "city",
        "interval_count",
        "direct_wue_valid_hours",
        "direct_water_supported_hours_l",
        "indirect_water_full_day_l",
        "total_water_supported_hours_l",
    }

    missing = required_columns.difference(daily.columns)

    if missing:
        raise ValueError(
            f"Missing required daily CSV columns: {sorted(missing)}"
        )

    daily["date_utc"] = pd.to_datetime(
        daily["date_utc"], errors="raise"
    )

    daily["month_number"] = daily["date_utc"].dt.month

    return daily


# ============================================================
# 3. AGGREGATE DAILY DATA INTO MONTHLY DATA
# ============================================================

def create_monthly_data(daily: pd.DataFrame) -> pd.DataFrame:

    monthly = (
        daily.groupby(
            ["country", "city", "month_number"],
            as_index=False
        )
        .agg(
            interval_count=("interval_count", "sum"),

            direct_wue_valid_hours=(
                "direct_wue_valid_hours", "sum"
            ),

            direct_water_supported_hours_l=(
                "direct_water_supported_hours_l",
                lambda x: x.sum(min_count=1)
            ),

            indirect_water_full_month_l=(
                "indirect_water_full_day_l", "sum"
            ),

            total_water_supported_hours_l=(
                "total_water_supported_hours_l",
                lambda x: x.sum(min_count=1)
            ),
        )
    )

    monthly["direct_wue_coverage_pct"] = (
        monthly["direct_wue_valid_hours"]
        / monthly["interval_count"]
        * 100
    )

    return monthly


# ============================================================
# 4. CREATE ANIMATED LINE CHART
# ============================================================

def create_animation(
    monthly: pd.DataFrame,
    scenario: int,
    value_column: str,
    title: str,
    y_label: str,
    filename: str,
) -> None:

    fig, ax = plt.subplots(figsize=(13, 6))

    months = np.arange(1, 13)
    country_series = {}

    # Prepare the monthly series for each country.
    for (country, city), data in monthly.groupby(
        ["country", "city"]
    ):

        values = (
            data.set_index("month_number")[value_column]
            .reindex(months)
            .to_numpy(dtype=float)
        )

        country_series[country] = values

    finite_arrays = [
        values[np.isfinite(values)]
        for values in country_series.values()
        if np.isfinite(values).any()
    ]

    if not finite_arrays:
        plt.close(fig)
        raise ValueError(
            f"No valid monthly values for {value_column}."
        )

    max_y = max(
        float(np.concatenate(finite_arrays).max()) * 1.10,
        1.0
    )

    # Create one line for each country.
    lines = {}

    for country in country_series:

        line, = ax.plot(
            [],
            [],
            marker="o",
            linewidth=2,
            label=country
        )

        lines[country] = line

    ax.set_xlim(1, 12)
    ax.set_ylim(0, max_y)

    ax.set_xticks(months)
    ax.set_xticklabels(calendar.month_abbr[1:])

    ax.set_xlabel("Month")
    ax.set_ylabel(y_label)

    ax.grid(axis="y", alpha=0.3)

    ax.legend(
        title="Country",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    # Update the graph one month at a time.
    def update(frame):

        month_count = frame + 1

        for country, line in lines.items():

            line.set_data(
                months[:month_count],
                country_series[country][:month_count]
            )

        ax.set_title(
            f"{title}\nThrough "
            f"{calendar.month_name[month_count]} 2023"
        )

        return list(lines.values())

    animation = FuncAnimation(
        fig,
        update,
        frames=12,
        interval=1000,
        repeat=True,
        blit=False
    )

    output_file = CHARTS_DIR / filename

    animation.save(
        output_file,
        writer=PillowWriter(fps=1)
    )

    plt.close(fig)

    print(f"GIF created: {output_file}")


# ============================================================
# 5. GENERATE THREE ANIMATIONS
# ============================================================

def generate_visualizations(scenario: int):

    print("\n" + "=" * 65)
    print(f"GENERATING MONTHLY WATER ANIMATIONS - SCENARIO {scenario}")
    print("=" * 65)

    daily = load_daily_data(scenario)

    monthly = create_monthly_data(daily)

    # Save the aggregated monthly data.
    monthly_file = (
        MONTHLY_DIR
        / f"monthly_water_summary_scenario_{scenario}_{WORKLOAD_SLUG}.csv"
    )

    monthly.to_csv(monthly_file, index=False)

    print(f"Monthly CSV saved: {monthly_file}")

    # Animation 1: Indirect water.
    create_animation(
        monthly,
        scenario,
        "indirect_water_full_month_l",
        "Monthly Indirect Water Consumption",
        "Indirect water consumption (Litres/month)",
        f"indirect_scenario_{scenario}_{WORKLOAD_SLUG}.gif"
    )

    # Animation 2: Direct water.
    create_animation(
        monthly,
        scenario,
        "direct_water_supported_hours_l",
        "Monthly Direct Water Consumption (Supported Hours)",
        "Direct water consumption (Litres; supported hours)",
        f"direct_scenario_{scenario}_{WORKLOAD_SLUG}.gif"
    )

    # Animation 3: Combined water.
    create_animation(
        monthly,
        scenario,
        "total_water_supported_hours_l",
        "Monthly Combined Water (Supported Hours Only)",
        "Water consumption (Litres; supported hours)",
        f"total_scenario_{scenario}_{WORKLOAD_SLUG}.gif"
    )

    print("\nAll three animations generated successfully!")


# ============================================================
# 6. MAIN
# ============================================================

def main():

    if not DAILY_RESULTS_DIR.exists():
        raise FileNotFoundError(
            f"Daily results folder does not exist: {DAILY_RESULTS_DIR}"
        )

    for scenario in SCENARIOS:
        generate_visualizations(scenario)

    print("\n" + "=" * 65)
    print("MONTHLY VISUALIZATION GENERATION COMPLETED")
    print(f"Charts folder: {CHARTS_DIR}")
    print(f"Monthly CSV folder: {MONTHLY_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
