# Project 1: Large-Scale Regression Inference on SeaWulf

This project compares model-based ordinary least squares inference, the standard bootstrap, and the Bag of Little Bootstraps (BLB) for a linear regression analysis with 500,000 observations. The analysis was developed for AMS 598: Big Data Analysis at Stony Brook University and executed on the university's [SeaWulf high-performance computing cluster](https://rci.stonybrook.edu/HPC/understanding-SeaWulf).

The implementation emphasizes reproducible large-scale statistical computing through fixed random seeds, explicit resource allocation, process-level parallelism, and controlled numerical-library threading.

## Repository contents

| File | Description |
| --- | --- |
| `project1.py` | Python program implementing the three regression-inference workflows. |
| `project1.slurm` | Slurm submission script for running the analysis on SeaWulf. |
| `README.md` | Project overview and reproduction instructions. |
| `report.pdf` | Final report summarizing the methods, results, and conclusions. |

Course-provided data, assignment instructions, raw Slurm output files, and local environment files are not redistributed in this repository.

## Data and fixed settings

`project1.py` uses the following settings:

```python
DATA_DIR = "/gpfs/projects/AMS598/projects2026_data/project1_data"
N_PROCESSES = 5
B = 5000
N_BAGS = 5
FULL_SAMPLE_SIZE = 500000
```

The program reads `data_1.csv` through `data_5.csv` from `DATA_DIR`. Each file contains 100,000 observations. The response is `y`, and the predictors are `X1`, `X2`, `X3`, `X4`, and `X5`.

To change the process count, set `N_PROCESSES` in `project1.py` and `--cpus-per-task` in `project1.slurm` to the same value.

## Analysis workflow

The program defines and runs three functions in sequence.

### 1. Model-based linear regression

`linear_regression()` combines the five datasets, fits ordinary least squares to all 500,000 observations, and reports each coefficient estimate, model-based standard error, and 95% confidence interval.

### 2. Standard bootstrap

`standard_bootstrap()` uses GNU Parallel to launch five batches. The internal variable `batch_id` identifies a batch and is not a user input. Each batch loads the combined dataset and performs 1,000 bootstrap fits. The parent process combines all 5,000 coefficient estimates and reports their mean, empirical standard error, and 2.5th and 97.5th percentiles.

### 3. Bag of Little Bootstraps

`blb()` treats each CSV file as one predefined bag of 100,000 observations. GNU Parallel launches one process per bag, and `bag_id` identifies the file assigned to that process. Each bag produces 1,000 multinomially weighted resamples with a nominal sample size of 500,000.

Weighted least squares gives the same coefficient estimate as physically repeating each observation according to its multinomial count, while avoiding construction of a full resampled dataset. The program calculates the coefficient mean, empirical standard error, and percentile endpoints within each bag and then averages each quantity across the five bags.

The following block runs all three methods in one execution:

```python
if __name__ == "__main__":
    linear_regression()
    standard_bootstrap()
    blb()
```

## Parallel implementation

The Slurm job requests one task with five CPUs. GNU Parallel starts five Python processes, and the numerical libraries are restricted to one thread per process so that the workflow remains within the allocated CPU resources.

- Standard bootstrap: five processes, each performing 1,000 fits.
- BLB: five processes, one for each 100,000-row bag.
- Reproducibility: fixed random seeds are used throughout the resampling workflow.

## Requirements

### SeaWulf modules

- `anaconda/3`
- `slurm`
- `gnu-parallel/6.0` (GNU Parallel)

### Python packages

- Python 3
- NumPy 1.26.4
- pandas 2.2.3
- SciPy 1.11.4
- statsmodels 0.14.4

## One-time Python environment setup

Log in to a SeaWulf login node. Replace `YOUR_COURSE_DIRECTORY` with your assigned directory in the course workspace, then run:

```bash
module load anaconda/3

python -m venv /gpfs/projects/AMS598/class2026/YOUR_COURSE_DIRECTORY/project1_env
source /gpfs/projects/AMS598/class2026/YOUR_COURSE_DIRECTORY/project1_env/bin/activate

python -m pip install --only-binary=:all: \
  numpy==1.26.4 \
  pandas==2.2.3 \
  scipy==1.11.4 \
  statsmodels==0.14.4

python -c "import numpy, pandas, scipy, statsmodels; print('Packages available')"
deactivate
```

Update the virtual-environment activation line in `project1.slurm` to use your own environment path. Adjust `DATA_DIR` in `project1.py` if you store the data in another location.

The `--only-binary=:all:` option requires precompiled packages and prevents `pip` from attempting a source build with SeaWulf's older system compiler.

## Submit the analysis

Connect through a Milan login node:

```bash
ssh YOUR_NETID@milan.seawulf.stonybrook.edu
```

Replace `YOUR_NETID` with your SeaWulf login and `YOUR_COURSE_DIRECTORY` with your assigned course directory. Place `project1.py` and `project1.slurm` in the same directory and submit the job:

```bash
cd /gpfs/projects/AMS598/projects2026_submission/YOUR_COURSE_DIRECTORY/project1_submission
module load slurm
sbatch project1.slurm
```

Do not run `python project1.py` directly on the login node. The Slurm script sends the computation to a compute node, loads Anaconda and GNU Parallel, activates `project1_env`, and runs:

```bash
python project1.py
```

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
tail -f project1_123456.out
```

Press <kbd>Ctrl</kbd>+<kbd>C</kbd> to stop following the output; this does not cancel the job. After the job finishes, inspect the complete output with:

```bash
less project1_123456.out
```

The Slurm output file contains both the printed statistical results and any error messages. The Python program creates no separate result or intermediate files.

To cancel a running job, use:

```bash
scancel JOBID
```

## Results summary

The three methods produced closely aligned coefficient estimates and identical conclusions about which 95% confidence intervals excluded zero. The BLB confidence-interval widths averaged 88.4% of the corresponding model-based widths, while the standard-bootstrap widths averaged 96.4%.

These interval-width comparisons are descriptive for this dataset. Shorter intervals do not by themselves establish better frequentist coverage.

## Reproducibility notes

- The analysis uses fixed random seeds.
- The Python package versions are pinned above.
- The Slurm allocation and Python process count are matched at five CPUs.
- Numerical libraries are limited to one thread per process.
- Course-provided data are read from the fixed SeaWulf project directory and are not redistributed.

## Course context

This work is the first of three individual projects completed for AMS 598: Big Data Analysis at Stony Brook University, Fall 2026. See the [course portfolio](../README.md) for an overview of all three projects.

## Author

Kai Li.
