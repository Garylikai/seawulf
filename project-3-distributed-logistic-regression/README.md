# Project 3: Distributed Logistic Regression on SeaWulf

This project fits one unpenalized logistic regression model across ten data partitions using the consensus form of the alternating direction method of multipliers (ADMM). The analysis was developed for AMS 598: Big Data Analysis at Stony Brook University and executed on the university's [SeaWulf high-performance computing cluster](https://rci.stonybrook.edu/HPC/understanding-SeaWulf).

The implementation assigns one partition to each Message Passing Interface (MPI) process. Each process fits its local logistic problem and uses collective reductions to reach a common set of coefficient estimates. The observation rows stay with their assigned processes throughout the computation.

## Repository contents

| File | Description |
| --- | --- |
| `project3.py` | Python program implementing consensus ADMM with NumPy and mpi4py. |
| `project3.slurm` | Slurm submission script for running the analysis on SeaWulf. |
| `README.md` | Project overview and reproduction instructions. |
| `report.pdf` | Final report summarizing the methods, results, and conclusions. |

Course-provided data, assignment instructions, raw Slurm output files, and local environment files are not redistributed in this repository.

## Data and fixed settings

`project3.py` uses the following settings:

```python
DATA_DIR = "/gpfs/projects/AMS598/projects2026_data/project3_data"
RHO = 1.0
MAX_ADMM_ITERATIONS = 1000
ABS_TOL = 1e-7
REL_TOL = 1e-6
MAX_NEWTON_ITERATIONS = 50
NEWTON_TOL = 1e-9
```

The program reads `project3_data_part1.csv` through `project3_data_part10.csv` from `DATA_DIR`. Each file contains a header and numeric observations in the order `y`, `x1`, …, `x25`. The response `y` is binary. The model estimates an intercept and 25 slopes.

The program detects input files that match `project3_data_part*.csv` and sorts them by part number. For a different number of files, set `--ntasks` in `project3.slurm` to match. The launch command uses `SLURM_NTASKS`. The program stops with an error if the number of MPI processes and the number of files differ. No command-line arguments are required.

`RHO` controls the ADMM agreement penalty. `ABS_TOL` and `REL_TOL` set the parameters for the global residual tolerances. `NEWTON_TOL` sets the threshold for the largest absolute component of the local gradient.

## Analysis workflow

The program uses three functions to load the partitions, solve the local problems, and coordinate the consensus fit.

### 1. Load one partition per process

`load_data()` assigns one CSV file to each MPI process. Rank 0 reads part 1, rank 1 reads part 2, and so on. Each process copies its response column and replaces that column with ones in memory to construct the intercept column of its design matrix. The input file is unchanged.

### 2. Solve the local logistic problems

`local_update(X, y, beta, consensus, dual, loss_scale)` minimizes the partition's negative log-likelihood plus the quadratic ADMM agreement term. It starts from the previous local coefficient vector and uses Newton's method, halving the step as needed to obtain sufficient decrease.

Every partition's summed loss is divided by the same value: the total number of observations divided by the number of partitions. This common scaling preserves the pooled maximum-likelihood solution even when the partitions have different sizes. The ADMM term enforces agreement during optimization; the resulting model has no ridge or lasso penalty.

### 3. Update the consensus and check convergence

`logistic_regression(X, y)` runs the ADMM iterations. After the local updates, MPI `Allreduce` sums each process's local coefficient vector plus its scaled dual vector. Each process divides that sum by the process count to obtain the same consensus vector, then updates its local dual vector.

A second collective reduction supplies the quantities used to check both stopping criteria:

- The primal residual measures disagreement between the local coefficient vectors and the consensus vector.
- The dual residual measures the scaled change in the consensus vector between iterations.

Every process stops at the same iteration when both residuals meet their tolerances. Rank 0 prints the iteration count, MPI process count, and 26 consensus estimates. If a local fit or ADMM fails to converge within its limit, the program reports an error.

## Parallel implementation

The Slurm job requests one node with ten tasks and one CPU per task. Each MPI process keeps its assigned partition in memory, and numerical libraries use one thread per process.

- Local computation: ten processes, one per CSV file, solve their local problems in parallel.
- Communication: MPI collective reductions combine observation counts, sums of local coefficient and dual vectors, and residual summaries.
- Output: only rank 0 prints the combined result. The Python program creates no intermediate or separate result files.

## Requirements

### SeaWulf modules

- `slurm`
- `mpi4py/latest`

### Python packages

- Python 3
- NumPy
- mpi4py

The SeaWulf module supplies the Python and MPI environment used by the submission script. A separate virtual environment or `pip` installation is unnecessary if the import check below succeeds.

## Python environment setup

Log in to a SeaWulf login node and check the required imports:

```bash
module purge
module load slurm
module load mpi4py/latest

python -c "import numpy; from mpi4py import MPI; print('Packages available')"
```

The Slurm script loads both modules again for the compute-node processes. Loading Slurm after `module purge` makes `srun` available to the MPI launcher.

## Submit the analysis

Connect through a Milan login node:

```bash
ssh YOUR_NETID@milan.seawulf.stonybrook.edu
```

Use your SeaWulf login in place of `YOUR_NETID`. Place `project3.py` and `project3.slurm` in the same directory. Replace `YOUR_COURSE_DIRECTORY` below with your assigned course directory:

```bash
cd /gpfs/projects/AMS598/projects2026_submission/YOUR_COURSE_DIRECTORY/project3_submission
module load slurm
sbatch project3.slurm
```

Submit the analysis through Slurm so that it runs on a compute node. The script requests 64 GB of total memory and a four-hour time limit on `short-40core-shared`. The memory request may need adjustment for other input sizes. The script runs:

```bash
mpirun -np "$SLURM_NTASKS" python -u -m mpi4py project3.py
```

The `-u` option prints output promptly. The `-m mpi4py` option aborts the MPI run if a process raises an unhandled exception.

Slurm sets `SLURM_SUBMIT_DIR` automatically, so the following line in the submission script does not require editing:

```bash
cd "$SLURM_SUBMIT_DIR"
```

## Monitor and inspect results

After `sbatch` reports a job ID, check the job queue:

```bash
squeue -u "$USER"
```

For example, if the job ID is `123456`, monitor the output with:

```bash
tail -f project3_123456.out
```

Press <kbd>Ctrl</kbd>+<kbd>C</kbd> to stop following the output; this does not cancel the job. The output file may remain empty while the program runs because the results are printed after convergence.

After the job finishes, inspect the output and check the status:

```bash
less project3_123456.out
sacct -j 123456 --format=JobID,State,ExitCode
```

The output file is written in the submission directory and contains the estimates and any error messages.

To cancel a running job, use:

```bash
scancel JOBID
```

## Results summary

The SeaWulf run met both residual criteria after 961 ADMM iterations with ten MPI processes, within the 1,000-iteration limit. The consensus estimates were:

| Term | Estimate |
| --- | ---: |
| Intercept | 0.49485540 |
| x1 | 0.09431244 |
| x2 | -0.19769428 |
| x3 | 0.00483271 |
| x4 | 0.30692164 |
| x5 | -0.00107698 |
| x6 | -0.00190672 |
| x7 | 0.00032463 |
| x8 | 0.00004803 |
| x9 | 0.00096511 |
| x10 | 0.01044598 |
| x11 | 0.00129585 |
| x12 | 0.00405007 |
| x13 | -0.00521014 |
| x14 | 0.00344920 |
| x15 | -0.00737095 |
| x16 | -0.00616644 |
| x17 | -0.00835461 |
| x18 | -0.00772793 |
| x19 | -0.00215430 |
| x20 | 0.00556120 |
| x21 | -0.00676762 |
| x22 | 0.00256056 |
| x23 | -0.10103293 |
| x24 | 0.25541415 |
| x25 | 0.00468868 |

The largest positive slopes were for `x4` and `x24`; `x2` had the most negative slope. These estimates describe changes in fitted log odds per unit of each predictor on its recorded scale. The run did not estimate standard errors or confidence intervals.

## Reproducibility notes

- The data files are assigned in numeric part order, with one file per MPI process.
- Local coefficients, the consensus vector, and scaled dual variables are initialized to zero. The program uses no random sampling.
- The same ADMM and Newton settings apply to all processes.
- The Slurm allocation matches the ten MPI processes, and numerical libraries use one thread per process.
- SeaWulf supplies the environment through `mpi4py/latest`; individual Python package versions are not pinned.
- Course-provided data are read from the fixed SeaWulf project directory and are not redistributed.

## Course context

This work is the third and final individual project completed for AMS 598: Big Data Analysis at Stony Brook University, Fall 2026. See the [course portfolio](../README.md) for an overview of all three projects.

## Author

Kai Li.
