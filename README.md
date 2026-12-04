# Comparing Machine Learning and Threshold-Based Congestion Detection in IoT Networks

This repository contains the simulation code, dataset, machine learning experiments, and experimental results associated with a research paper conducted at University West, Sweden.

## Project overview

The study investigates whether machine learning provides an advantage over conventional threshold-based congestion detection in a simulated IoT network.

Three detection methods are evaluated:

- Delay-based threshold detection
- Decision Tree
- Random Forest

The dataset consists of 1,200 five-second measurement windows collected from 100 ns-3 simulation runs. Congestion is defined as the occurrence of packet drops in the bottleneck FIFO queue.

## Simulation environment

- Ubuntu 24.04 LTS
- ns-3.48
- Python 3.12.3
- NumPy 1.26.4
- Pandas 2.1.4
- Scikit-learn 1.4.1.post1
- Matplotlib 3.6.3

## Network configuration

- Four UDP sensors
- 100 Mbps sensor-to-router links
- Shared 5 Mbps bottleneck
- FIFO queue discipline with a capacity of 100 packets
- 512-byte application packets
- Randomly varying sensor transmission rates
- 100 simulation runs
- 12 measurement windows per run
- Random seed: 12345

## Dataset

The original dataset is provided in `iot_ml_dataset.csv`.

It contains:

- 1,200 measurement windows
- 1,017 non-congested windows
- 183 congested windows

Throughput and mean delay are used as machine learning features. Packet drops are used to define the congestion label but are not included as input features.

## Reproducing the machine learning experiments

From the repository directory, run:

    python3 ml_compare_10runs.py
    python3 ml_compare_weights.py
    python3 ml_random_forest.py

All experiments use ten grouped 80/20 train/test splits to prevent measurement windows from the same simulation run from appearing in both training and test sets.

The threshold is selected using training data only.

The reported Decision Tree results correspond to the model without class weighting. Additional exploratory experiments are retained in the original scripts.

## Results

Mean and standard deviation across ten train/test splits:

| Metric | Threshold | Decision Tree | Random Forest |
|---|---|---|---|
| Accuracy | 0.975 ± 0.006 | 0.971 ± 0.010 | 0.976 ± 0.006 |
| Precision | 0.966 ± 0.036 | 0.966 ± 0.023 | 0.981 ± 0.027 |
| Recall | 0.865 ± 0.038 | 0.843 ± 0.059 | 0.862 ± 0.037 |
| F1-score | 0.912 ± 0.020 | 0.899 ± 0.032 | 0.917 ± 0.018 |

Random Forest achieved the highest mean F1-score, although the improvement over threshold-based detection was small.

## Regenerating the simulation dataset

An existing ns-3.48 installation is required.

1. Copy `iot-congestion-v6.cc` into the `scratch/` directory of the ns-3 installation.
2. Copy `generate_dataset.sh` into the ns-3 root directory.
3. From the ns-3 root directory, execute:

       bash generate_dataset.sh

The script runs 100 simulations and combines the resulting CSV files into `iot_ml_dataset.csv`.

Note that existing output files with the same names may be overwritten.

## Reproducibility

The published dataset has been verified against the 100 original simulation output files.

The dataset generation script (generate_dataset.sh) has been tested by rerunning all 100 simulations using the original simulation parameters and random seed.

The regenerated dataset matches the original dataset exactly. All 1,200 rows and 10 columns were compared without numerical tolerance. Identical SHA-256 checksums further confirmed that the original, regenerated, and repository datasets on Ubuntu were byte-for-byte identical.

All reported machine learning metrics were reproduced to three decimal places using the included dataset and original analysis scripts.

The figure generation script has also been successfully tested.

These reproducibility tests were performed using the existing experimental environment. Reproduction in a fresh ns-3 installation has not been evaluated.

## Author

Joel Andell Hansén

University West, Trollhättan, Sweden

2026
