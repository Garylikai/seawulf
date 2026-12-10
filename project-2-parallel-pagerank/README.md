# Project 2: Parallel PageRank on SeaWulf

This project implements PageRank using MapReduce-style aggregation with the Message Passing Interface (MPI) to identify the ten highest-ranked webpages in ten synthetic link files. The analysis was developed for AMS 598: Big Data Analysis at Stony Brook University and executed on the university's [SeaWulf high-performance computing cluster](https://rci.stonybrook.edu/HPC/understanding-SeaWulf).

The implementation emphasizes reproducible parallel computing through explicit resource allocation, chunked input processing, MPI collective reductions, and controlled numerical-library threading.

## Repository contents

| File | Description |
| --- | --- |
| `project2.py` | Python program implementing parallel PageRank with NumPy and mpi4py. |
| `project2.slurm` | Slurm submission script for running the analysis on SeaWulf. |
| `README.md` | Project overview and reproduction instructions. |
| `report.pdf` | Final report summarizing the methods, results, and conclusions. |

Course-provided data, assignment instructions, raw Slurm output files, and local environment files are not redistributed in this repository.

## Data and fixed settings

`project2.py` uses the following settings:

```python
DATA_DIR = "/gpfs/projects/AMS598/projects2026_data/project2_data"
WORK_DIR = "/gpfs/projects/AMS598/class2026/kai_li/project2_work"
N_FILES = 10
BETA = 0.8
N_ITERATIONS = 4
TOP_N = 10
CHUNK_SIZE = 1000000
```

The program reads `data1.txt` through `data10.txt` from `DATA_DIR`. Each row contains two comma-separated integer webpage IDs. The first page links to the second page. The webpage set includes all IDs appearing in either column.

The assignment uses six MPI processes. To change the process count, adjust `--ntasks` in `project2.slurm`. The launch command uses `SLURM_NTASKS`, and the Python program obtains the process count through `comm.Get_size()`. No process-count setting needs to be changed in `project2.py`.

`WORK_DIR` is created automatically and requires write access. When using another account or data location, update `DATA_DIR`, `WORK_DIR`, and the account-specific paths in the commands below.

## Analysis workflow

The program defines and runs two functions in sequence, followed by a final ranking step.

### 1. Prepare the graph data

`prepare_data(work_dir)` assigns input files to MPI processes in round-robin order. With six processes, rank 0 reads files 1 and 7, rank 1 reads files 2 and 8, rank 2 reads files 3 and 9, rank 3 reads files 4 and 10, rank 4 reads file 5, and rank 5 reads file 6.

Each process reads its assigned files in chunks of up to 1,000,000 links and saves temporary binary `.npy` chunks. These chunks avoid repeated parsing of the text files during the PageRank iterations. MPI reductions combine outgoing-link counts and identify all webpages appearing in the input.

### 2. Perform four PageRank updates

`pagerank(chunk_files, outdegree, present)` initializes every existing webpage with an equal score and performs exactly four updates with a damping factor of 0.8.

For each update, every process divides source-page scores by their outgoing-link counts and groups the contributions from its assigned links by destination page. An MPI `Allreduce` operation sums matching destination contributions across processes.

Each update also distributes the taxation term uniformly across all existing pages and redistributes the total score of dangling pages, which have no outgoing links. Unused webpage-ID positions remain at zero and are excluded from the webpage count and final ranking.

### 3. Report the top ten webpages

Every MPI process calls both functions. After the four updates, only rank 0 sorts and prints the ten webpages with the largest scores. Results are ordered by decreasing PageRank, with increasing webpage ID used to break ties.

MPI ranks identify processes. They are separate from webpage IDs and PageRank scores.

## Parallel implementation

The Slurm job requests one node with six tasks and one CPU per task. MPI launches six Python processes, and the numerical libraries are restricted to one thread per process so that the workflow remains within the allocated CPU resources.

- Input processing: ten files are distributed across the six processes in round-robin order.
- PageRank updates: each process computes incoming-link contributions from its assigned chunks, and MPI collective reductions combine the results.
- Shared state: every process holds the complete global outgoing-link counts, page-presence mask, and score vector.
- Temporary storage: each process uses a unique subdirectory under `WORK_DIR` for its binary chunks.

Chunking limits the number of input links read at once. The global arrays remain in memory on every process and are indexed by the original webpage IDs, so their size depends on the largest ID.

## Requirements

### SeaWulf modules

- `slurm`
- `mpi4py/latest`

### Python packages

- Python 3
- NumPy
- mpi4py

The SeaWulf module supplies the Python and MPI environment used by the submission script. A separate virtual environment or `pip` installation is not required for this setup.

## Python environment setup

Log in to a SeaWulf login node and check the required imports:

```bash
module purge
module load slurm
module load mpi4py/latest

python -c "import numpy; from mpi4py import MPI; print('Packages available')"
```

The Slurm script loads both modules again so that the compute-node processes use the required environment. Loading Slurm after `module purge` restores Slurm commands, including `srun`, for the MPI launcher.

## Submit the analysis

Connect through a Milan login node:

```bash
ssh YOUR_NETID@milan.seawulf.stonybrook.edu
```

Replace `YOUR_NETID` with your SeaWulf login and `YOUR_COURSE_DIRECTORY` with your assigned course directory. Place `project2.py` and `project2.slurm` in the submission directory, then submit the job:

```bash
cd /gpfs/projects/AMS598/projects2026_submission/YOUR_COURSE_DIRECTORY/project2_submission
module load slurm
sbatch project2.slurm
```

Do not run `python project2.py` directly on the login node. The Slurm script sends the computation to a compute node, requests 16 GB of memory and a four-hour time limit on `short-40core-shared`, loads Slurm and mpi4py, and runs:

```bash
mpirun -np "$SLURM_NTASKS" python -u -m mpi4py project2.py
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
tail -f project2_123456.out
```

Press <kbd>Ctrl</kbd>+<kbd>C</kbd> to stop following the output; this does not cancel the job. The program prints its results only after all four iterations, so the output file may remain empty while the computation is running.

After the job finishes, inspect the complete output with:

```bash
less project2_123456.out
```

To check the recorded job status and exit code, run:

```bash
sacct -j 123456 --format=JobID,State,ExitCode
```

`COMPLETED` with exit code `0:0` indicates that the job script finished without a reported failure or terminating signal.

The Slurm output file contains the final ranking and any error messages. The Python program creates no separate permanent result files. Temporary process subdirectories and their `.npy` chunks are removed on normal completion; `WORK_DIR` itself remains.

To cancel a running job, use:

```bash
scancel JOBID
```

## Results summary

After four updates with a damping factor of 0.8, the program produced the following top-ten ranking:

| Position | Webpage ID | PageRank |
| --- | --- | --- |
| 1 | 9698762 | 2.931257152556e-05 |
| 2 | 2370838 | 2.917524835359e-05 |
| 3 | 8941371 | 2.812755530601e-05 |
| 4 | 7679255 | 2.768037774486e-05 |
| 5 | 447937 | 2.758380959677e-05 |
| 6 | 4097027 | 2.331840787472e-05 |
| 7 | 3361159 | 2.212645668752e-05 |
| 8 | 1697611 | 2.102946990252e-05 |
| 9 | 5741630 | 1.816490881191e-05 |
| 10 | 6998274 | 1.559311415197e-05 |

Two SeaWulf runs produced the same top-ten webpage IDs and scores at the printed precision.

These results describe the ranking after the four updates required by the assignment. Convergence was not assessed, and further iterations could change the scores or their ordering. PageRank summarizes the supplied link structure under the chosen damping and taxation settings; it does not measure webpage content quality.

## Reproducibility notes

- The input-file order, uniform initial scores, damping factor, and iteration count are fixed.
- No random sampling is used in the PageRank computation.
- The Slurm allocation and MPI process count are matched at six CPUs.
- Numerical libraries are limited to one thread per process.
- Webpage-ID order breaks ties in the final ranking.
- The two recorded runs agree at the printed precision. Floating-point reductions can differ with changes in process count, MPI implementation, or numerical environment.
- The environment is supplied by SeaWulf's `mpi4py/latest` module; individual Python package versions are not pinned.
- Course-provided data are read from the fixed SeaWulf project directory and are not redistributed.

## Course context

This work is the second of three individual projects completed for AMS 598: Big Data Analysis at Stony Brook University, Fall 2026. See the [course portfolio](../README.md) for an overview of all three projects.

## Author

Kai Li.
