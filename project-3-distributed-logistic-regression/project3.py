#!/usr/bin/env python3

"""AMS 598 Project 3: logistic regression using consensus ADMM and MPI."""

from pathlib import Path

import numpy as np
from mpi4py import MPI


DATA_DIR = "/gpfs/projects/AMS598/projects2026_data/project3_data"  # path to the input data directory
RHO = 1.0  # ADMM agreement penalty; this is not a ridge penalty on the final coefficients
MAX_ADMM_ITERATIONS = 1000  # stop with an error if consensus ADMM does not converge
ABS_TOL = 1e-7  # absolute tolerance for the ADMM residuals
REL_TOL = 1e-6  # relative tolerance for the ADMM residuals
MAX_NEWTON_ITERATIONS = 50  # maximum iterations for each local logistic fit
NEWTON_TOL = 1e-9  # local fit stops when every gradient component is sufficiently small
COEFFICIENTS = ["Intercept"] + [f"x{i}" for i in range(1, 26)]

comm = MPI.COMM_WORLD  # communicator containing every process in this MPI run
rank = comm.Get_rank()  # this process's identifier: 0, ..., size - 1
size = comm.Get_size()  # number of MPI processes requested in the Slurm script


def load_data():
    """Read one CSV file per process and construct its local design matrix."""
    files = sorted(
        Path(DATA_DIR).glob("project3_data_part*.csv"),
        key=lambda path: int(path.stem.split("part")[-1]),  # sort by part number, so part10 follows part9
    )
    if len(files) != size:
        raise ValueError(f"Found {len(files)} data files; launch one MPI process per file.")

    # The columns are y, x1, ..., x25. Skip the header and keep all observations.
    X = np.loadtxt(files[rank], delimiter=",", skiprows=1, ndmin=2)
    y = X[:, 0].copy()  # preserve the response before replacing its column
    X[:, 0] = 1.0  # reuse the first column for the intercept; X now has 26 predictor columns

    return X, y


def local_update(X, y, beta, consensus, dual, loss_scale):
    """Minimize the local logistic loss plus the ADMM quadratic term."""
    target = consensus - dual  # the quadratic term pulls beta toward z - u_i

    for newton_iteration in range(MAX_NEWTON_ITERATIONS + 1):
        eta = X @ beta  # linear predictor for every local observation
        probabilities = np.exp(-np.logaddexp(0.0, -eta))  # stable calculation of 1 / (1 + exp(-eta))
        difference = beta - target

        # Gradient of f_i(beta) + (rho / 2) * ||beta - z + u_i||^2.
        gradient = X.T @ (probabilities - y) / loss_scale + RHO * difference
        if np.max(np.abs(gradient)) <= NEWTON_TOL:
            return beta
        if newton_iteration == MAX_NEWTON_ITERATIONS:
            break  # check the last allowed Newton step before reporting nonconvergence

        weights = probabilities * (1.0 - probabilities)
        # Multiply rows of X by their weights instead of constructing a large diagonal W matrix.
        hessian = X.T @ (weights[:, None] * X) / loss_scale + RHO * np.eye(len(beta))
        direction = np.linalg.solve(hessian, gradient)  # solve H * direction = gradient without inverting H

        # For binary y, log(1 + exp((1 - 2*y) * eta)) is the negative log-likelihood per observation.
        loss = np.logaddexp(0.0, (1.0 - 2.0 * y) * eta).sum() / loss_scale
        loss += 0.5 * RHO * np.dot(difference, difference)
        eta_direction = X @ direction
        step_size = 1.0

        # Halve the Newton step if necessary until the local objective decreases sufficiently.
        for _ in range(30):
            candidate = beta - step_size * direction
            candidate_eta = eta - step_size * eta_direction
            candidate_difference = candidate - target
            candidate_loss = np.logaddexp(0.0, (1.0 - 2.0 * y) * candidate_eta).sum() / loss_scale
            candidate_loss += 0.5 * RHO * np.dot(candidate_difference, candidate_difference)
            roundoff = 1e-14 * max(1.0, abs(loss))  # allow rounding at machine precision near the minimum

            if candidate_loss <= loss - 1e-4 * step_size * np.dot(gradient, direction) + roundoff:
                beta = candidate
                break
            step_size *= 0.5
        else:
            raise RuntimeError(f"Local Newton line search failed on rank {rank}.")

    raise RuntimeError(f"Local logistic fit did not converge on rank {rank}.")


def logistic_regression(X, y):
    """Obtain one consensus coefficient vector from all data partitions."""
    n_coefficients = len(COEFFICIENTS)
    beta = np.zeros(n_coefficients)  # this process's local coefficients, beta_i
    consensus = np.zeros(n_coefficients)  # shared coefficients, z
    dual = np.zeros(n_coefficients)  # this process's scaled dual variable, u_i

    # Divide every partition's summed loss by the SAME average partition size.
    # This common scaling leaves the pooled MLE unchanged, even when file sizes differ,
    # and keeps RHO comparable to the loss when there are many observations.
    loss_scale = comm.allreduce(len(y), op=MPI.SUM) / size

    for iteration in range(1, MAX_ADMM_ITERATIONS + 1):
        previous_consensus = consensus.copy()

        # Step 1: all processes solve their local problems in parallel, starting from their previous beta.
        beta = local_update(X, y, beta, consensus, dual, loss_scale)

        # Step 2: sum beta_i + u_i across processes and give the same result to every process.
        comm.Allreduce(beta + dual, consensus, op=MPI.SUM)
        consensus /= size

        # Step 3: accumulate each process's disagreement with the new consensus.
        residual = beta - consensus
        dual += residual

        # Combine squared norms to evaluate the stopping criteria for the entire distributed problem.
        local_norms = np.array([np.dot(residual, residual), np.dot(beta, beta), np.dot(dual, dual)])
        global_norms = np.empty(3)
        comm.Allreduce(local_norms, global_norms, op=MPI.SUM)

        primal_residual = np.sqrt(global_norms[0])  # disagreement between local and consensus coefficients
        dual_residual = RHO * np.sqrt(size) * np.linalg.norm(consensus - previous_consensus)
        primal_tolerance = np.sqrt(size * n_coefficients) * ABS_TOL + REL_TOL * max(
            np.sqrt(global_norms[1]), np.sqrt(size) * np.linalg.norm(consensus)
        )
        dual_tolerance = np.sqrt(size * n_coefficients) * ABS_TOL + REL_TOL * RHO * np.sqrt(global_norms[2])

        # Every process uses the same global quantities, so every process stops at the same iteration.
        if primal_residual <= primal_tolerance and dual_residual <= dual_tolerance:
            return consensus, iteration

    raise RuntimeError("ADMM did not converge within MAX_ADMM_ITERATIONS; no final estimates were reported.")


if __name__ == "__main__":
    X, y = load_data()
    estimates, iterations = logistic_regression(X, y)

    if rank == 0:  # rank 0 also computed above; only this process prints the shared results
        print("Logistic regression using consensus ADMM")
        print(f"Converged after {iterations} ADMM iterations using {size} MPI processes.")
        print(f"\n{'coefficient':<12} {'estimate':>16}")
        for coefficient, estimate in zip(COEFFICIENTS, estimates):
            print(f"{coefficient:<12} {estimate:16.8f}")
