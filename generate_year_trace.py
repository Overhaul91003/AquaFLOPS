import os
import math
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

os.makedirs("traces/year-workload", exist_ok=True)

start_ms = int(pd.Timestamp("2023-01-01T00:00:00Z").timestamp() * 1000)
hours_in_year = 365 * 24  # 8,760 hours
hour_ms = 3_600_000

tasks = []
fragments = []

for h in range(hours_in_year):
    load_factor = 0.4 + 0.45 * (0.5 * (1 + math.sin(2 * math.pi * (h % 24 - 6) / 24)))

    cpu_cores = 32
    cpu_cap_mhz = cpu_cores * 2500.0
    gpu_cores = 2560
    gpu_cap_mhz = gpu_cores * 1500.0

    tasks.append({
        "id": h,
        "submission_time": start_ms + h * hour_ms,
        "duration": hour_ms,
        "cpu_count": cpu_cores,
        "cpu_capacity": cpu_cap_mhz,
        "mem_capacity": 65536,  # 64 GiB in MiB
        "gpu_count": gpu_cores,
        "gpu_capacity": gpu_cap_mhz,
    })
    fragments.append({
        "id": h,
        "duration": hour_ms,
        "cpu_usage": cpu_cap_mhz * load_factor,
        "gpu_usage": gpu_cap_mhz * load_factor,
    })

tasks_df = pd.DataFrame(tasks)
tasks_df["submission_time"] = pd.to_datetime(tasks_df["submission_time"], unit="ms")

tasks_schema = pa.schema([
    pa.field("id", pa.int32(), nullable=False),
    pa.field("submission_time", pa.timestamp("ms"), nullable=False),
    pa.field("duration", pa.int64(), nullable=False),
    pa.field("cpu_count", pa.int32(), nullable=False),
    pa.field("cpu_capacity", pa.float64(), nullable=False),
    pa.field("mem_capacity", pa.int64(), nullable=False),
    pa.field("gpu_count", pa.int32(), nullable=True),
    pa.field("gpu_capacity", pa.float64(), nullable=True),
])

frag_schema = pa.schema([
    pa.field("id", pa.int32(), nullable=False),
    pa.field("duration", pa.int64(), nullable=False),
    pa.field("cpu_usage", pa.float64(), nullable=False),
    pa.field("gpu_usage", pa.float64(), nullable=True),
])

pq.write_table(
    pa.Table.from_pandas(tasks_df, schema=tasks_schema, preserve_index=False),
    "traces/year-workload/tasks.parquet",
)
pq.write_table(
    pa.Table.from_pandas(pd.DataFrame(fragments), schema=frag_schema, preserve_index=False),
    "traces/year-workload/fragments.parquet",
)

print(f"Regenerated 365-day trace with {len(tasks)} tasks.")
