#!/usr/bin/env bash

set -euo pipefail

mkdir -p ml_data

# Run 100 independent simulations.
for run in $(seq 1 100); do
    ./ns3 run "scratch/iot-congestion-v6 --seed=12345 --run=$run --csv=ml_data/run_$run.csv" > /dev/null
    echo "Completed run $run / 100"
done

# Combine the individual simulation results.
python3 - <<'PY'
import pandas as pd
from pathlib import Path

files = sorted(Path("ml_data").glob("run_*.csv"))

assert len(files) == 100

df = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

assert len(df) == 1200

df.to_csv("iot_ml_dataset.csv", index=False)

print("Total windows:", len(df))
print("Congestion distribution:")
print(df["congestion"].value_counts())
PY
