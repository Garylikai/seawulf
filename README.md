# Scalable Statistical Computing on SeaWulf

This repository contains the three individual projects completed for AMS 598: Big Data Analysis at Stony Brook University in Fall 2026. All three projects use Python and Slurm on the university's [SeaWulf high-performance computing cluster](https://rci.stonybrook.edu/HPC/understanding-SeaWulf).

The portfolio covers large-scale statistical inference, parallel graph computation, and distributed optimization. Each project includes its source code, Slurm submission script, reproduction instructions, and final report.

## Projects

| Project | Methods | Implementation | Report |
| --- | --- | --- | --- |
| [1. Large-scale regression inference](project-1-bootstrap-regression/README.md) | Model-based ordinary least squares (OLS) inference, standard bootstrap, and the Bag of Little Bootstraps (BLB). | GNU Parallel with five Python processes. | [PDF](project-1-bootstrap-regression/report.pdf) |
| [2. Parallel PageRank](project-2-parallel-pagerank/README.md) | PageRank with MapReduce-style aggregation and dangling-page handling. | NumPy, mpi4py, and six MPI processes. | [PDF](project-2-parallel-pagerank/report.pdf) |
| [3. Distributed logistic regression](project-3-distributed-logistic-regression/README.md) | Consensus form of the alternating direction method of multipliers (ADMM) with damped Newton updates. | NumPy, mpi4py, and ten MPI processes. | [PDF](project-3-distributed-logistic-regression/report.pdf) |

## Results summary

- **Project 1:** Analyzed 500,000 observations. The standard bootstrap used 5,000 resamples. BLB used five bags of 100,000 observations and 1,000 weighted resamples per bag. All three methods produced closely aligned coefficient estimates and agreed on which 95% confidence intervals excluded zero.
- **Project 2:** Read ten synthetic directed-link files in chunks and aggregated incoming-link contributions using MPI collective reductions. Two runs produced the same top-ten webpage IDs and scores at the printed precision after four prescribed PageRank iterations.
- **Project 3:** Estimated one unpenalized logistic regression model with an intercept and 25 slopes across ten data partitions, with one MPI process per partition. Both the primal and dual residual criteria were met after 961 ADMM iterations.

These results describe the supplied datasets and prescribed computational settings. The interval-width comparisons in Project 1 do not establish improved coverage, and the four PageRank iterations in Project 2 do not establish convergence.

## Repository contents

Each project directory contains four files:

- `projectN.py` — Python implementation, where `N` is the project number.
- `projectN.slurm` — Slurm submission script.
- `README.md` — data settings, method overview, computational requirements, and reproduction instructions.
- `report.pdf` — final course report describing the analysis, results, and conclusions.

## Requirements and computing environment

All three projects use Python 3 and Slurm. The project READMEs provide the exact setup instructions.

| Project | Main Python packages | SeaWulf modules | Original Slurm allocation |
| --- | --- | --- | --- |
| 1 | NumPy, pandas, SciPy, statsmodels | `slurm`, `anaconda/3`, `gnu-parallel/6.0` | 1 node, 1 task, 5 CPUs per task, 8 GB memory |
| 2 | NumPy, mpi4py | `slurm`, `mpi4py/latest` | 1 node, 6 tasks, 1 CPU per task, 16 GB memory |
| 3 | NumPy, mpi4py | `slurm`, `mpi4py/latest` | 1 node, 10 tasks, 1 CPU per task, 64 GB memory |

The scripts use a single numerical-library thread per Python process. Project 1 uses a separate environment with pinned package versions. Projects 2 and 3 use the Python and MPI environment supplied by SeaWulf's `mpi4py/latest` module.

## Run the projects

Clone the repository:

```bash
git clone https://github.com/Garylikai/seawulf.git
cd seawulf
```

Follow the environment setup and path instructions in the relevant project README before submitting a job. The programs retain the original course data paths, and some scripts contain account-specific working or environment paths. Adjust `DATA_DIR` in the relevant Python program if the data are stored elsewhere, `WORK_DIR` in `project2.py` for a writable temporary directory, and the virtual-environment activation path in `project1.slurm` for your own environment.

On a SeaWulf login node, enter the chosen project directory and submit its corresponding script. For example, after completing the Project 3 setup:

```bash
cd project-3-distributed-logistic-regression
module load slurm
sbatch project3.slurm
```

The detailed READMEs also explain how to monitor each job and inspect its results.

## Reproducibility and data availability

- Project 1 uses fixed random seeds for its resampling workflows.
- Projects 2 and 3 use deterministic initial values and fixed algorithm parameters.
- Each Slurm script records the requested computing resources and limits numerical-library threading.
- The final reports record the results of the SeaWulf runs. Exact numerical reproduction requires the original data and a compatible computing environment.
- Course-provided data, assignment instructions, raw job outputs, and local environment files are not redistributed. The original datasets require authorized access to the AMS 598 course storage on SeaWulf.

## Course context

AMS 598: Big Data Analysis, Department of Applied Mathematics and Statistics, Stony Brook University, Fall 2026. The three projects were completed from September through November 2026.

## License and citation

See the [MIT License](LICENSE) for the repository license.

If you refer to this implementation, please cite:

Li, K. (2026). *Scalable Statistical Computing on SeaWulf*. AMS 598 course project portfolio, Stony Brook University. [GitHub repository](https://github.com/Garylikai/seawulf).

## Author

Kai Li (kai.li@stonybrook.edu)

[Academic website](https://garylikai.github.io) · [LinkedIn](https://www.linkedin.com/in/garylikai/)
