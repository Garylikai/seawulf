#!/usr/bin/env python3

"""AMS 598 Project 1: linear regression, standard bootstrap, and Bag of Little Bootstraps (BLB)."""

import json
import subprocess

import numpy as np
import pandas as pd
import statsmodels.api as sm


DATA_DIR = "/gpfs/projects/AMS598/projects2026_data/project1_data" # path to the data directory
N_PROCESSES = 5 # number of parallel processes
B = 5000 # total number of bootstrap samples
N_BAGS = 5 # number of bags for BLB
FULL_SAMPLE_SIZE = 500000
PREDICTORS = ["X1", "X2", "X3", "X4", "X5"]
COEFFICIENTS = ["Intercept", "X1", "X2", "X3", "X4", "X5"]

def linear_regression():
    """Calculate the usual model-based linear regression confidence intervals."""
    datasets = [pd.read_csv(f"{DATA_DIR}/data_{i}.csv") for i in range(1, 6)]
    data = pd.concat(datasets, ignore_index=True)
    X = sm.add_constant(data[PREDICTORS])
    model = sm.OLS(data["y"], X).fit()
    lower, upper = model.conf_int(alpha=0.05).to_numpy().T

    results = pd.DataFrame(
        {
            "coefficient": COEFFICIENTS,
            "estimate": model.params.to_numpy(),
            "standard_error": model.bse.to_numpy(),
            "ci_95_lower": lower,
            "ci_95_upper": upper,
        }
    )

    print("Linear regression")
    print(results.to_string(index=False))


def standard_bootstrap(batch_id=None):
    """Calculate standard bootstrap percentile confidence intervals."""
    # Each batch returns its assigned bootstrap coefficient estimates.
    if batch_id is not None:
        datasets = [pd.read_csv(f"{DATA_DIR}/data_{i}.csv") for i in range(1, 6)]
        data = pd.concat(datasets, ignore_index=True)
        n = len(data)
        batch_replications = B // N_PROCESSES + int(batch_id < B % N_PROCESSES) # int(batch_id < B % N_PROCESSES) also handles cases where B is not divisible by N_PROCESSES
        rng = np.random.default_rng(123 + batch_id)
        estimates = np.empty((batch_replications, 6))

        for r in range(batch_replications):
            indices = rng.integers(0, n, size=n)
            sample = data.iloc[indices]
            X = sm.add_constant(sample[PREDICTORS])
            model = sm.OLS(sample["y"], X).fit()
            estimates[r] = model.params

        return estimates

    # The parent process starts one GNU Parallel process for each batch.
    commands = [
        f"python -c 'import json, project1; print(json.dumps(project1.standard_bootstrap({batch_id}).tolist()))'"
        for batch_id in range(N_PROCESSES)
    ]
    completed = subprocess.run(
        ["parallel", "--jobs", str(N_PROCESSES), "--keep-order"],
        input="\n".join(commands),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )

    batch_results = [
        np.array(json.loads(line))
        for line in completed.stdout.splitlines()
        if line.strip()
    ]
    bootstrap_estimates = np.vstack(batch_results)

    mean_estimate = np.mean(bootstrap_estimates, axis=0)
    standard_error = np.std(bootstrap_estimates, axis=0, ddof=1)
    lower, upper = np.percentile(bootstrap_estimates, [2.5, 97.5], axis=0)
    # The mean and standard error summarize the bootstrap distribution.
    # The percentile interval uses only its 2.5th and 97.5th percentiles.
    results = pd.DataFrame(
        {
            "coefficient": COEFFICIENTS,
            "mean_estimate": mean_estimate,
            "standard_error": standard_error,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
        }
    )

    print("\nStandard bootstrap")
    print(results.to_string(index=False))


def blb(bag_id=None):
    """Calculate Bag of Little Bootstraps (BLB) confidence intervals."""
    # Each process returns the coefficient estimates for one data bag.
    if bag_id is not None:
        bag_data = pd.read_csv(f"{DATA_DIR}/data_{bag_id}.csv")
        bag_size = len(bag_data)
        # The five CSV files serve as the five bags.
        replications_per_bag = B // N_BAGS # number of bootstrap samples per bag
        rng = np.random.default_rng(123 + bag_id)
        probabilities = np.full(bag_size, 1.0 / bag_size)
        estimates = np.empty((replications_per_bag, 6))
        X = sm.add_constant(bag_data[PREDICTORS])

        for r in range(replications_per_bag):
            # W_i is the number of times observation i appears in the bootstrap resample.
            # For a given bag, (W_1, W_2, ..., W_b) ~ Multinomial(FULL_SAMPLE_SIZE, (1/b, 1/b, ..., 1/b)), where b=bag_size.
            # The weights satisfy sum_{k=1}^{b}W_k=FULL_SAMPLE_SIZE. 
            # Some weights may be zero. Such observations do not appear in that resample. Other observations may have weights greater than one because they appear repeatedly.
            weights = rng.multinomial(FULL_SAMPLE_SIZE, probabilities)
            # Weighted least squares (WLS) produces the same coefficient estimates as physically repeating each bag observation W_k times using OLS.
            # The weighted representation avoids constructing a new FULL_SAMPLE_SIZE-row DataFrame.
            model = sm.WLS(bag_data["y"], X, weights=weights).fit()
            estimates[r] = model.params

        return estimates

    # The parent process starts one GNU Parallel process for each bag.
    commands = [
        f"python -c 'import json, project1; print(json.dumps(project1.blb({bag_id}).tolist()))'"
        for bag_id in range(1, N_BAGS + 1)
    ]
    completed = subprocess.run(
        ["parallel", "--jobs", str(N_PROCESSES), "--keep-order"],
        input="\n".join(commands),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )

    bag_results = [
        np.array(json.loads(line))
        for line in completed.stdout.splitlines()
        if line.strip()
    ]

    bag_means = []
    bag_standard_errors = []
    lower_bounds = []
    upper_bounds = []
    for estimates in bag_results:
        bag_means.append(np.mean(estimates, axis=0))
        bag_standard_errors.append(np.std(estimates, axis=0, ddof=1))
        lower, upper = np.percentile(estimates, [2.5, 97.5], axis=0)
        lower_bounds.append(lower)
        upper_bounds.append(upper)

    results = pd.DataFrame(
        {
            "coefficient": COEFFICIENTS,
            "mean_estimate": np.mean(bag_means, axis=0),
            "standard_error": np.mean(bag_standard_errors, axis=0),
            "ci_95_lower": np.mean(lower_bounds, axis=0),
            "ci_95_upper": np.mean(upper_bounds, axis=0),
        }
    )

    print("\nBag of Little Bootstraps (BLB)")
    print(results.to_string(index=False))


if __name__ == "__main__":
    linear_regression()
    standard_bootstrap()
    blb()
