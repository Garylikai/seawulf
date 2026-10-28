### Project 2: Parallel PageRank with MPI

Completed in October 2026 for AMS 598: Big Data Analysis.

Implemented PageRank in Python using NumPy and mpi4py on SeaWulf. The program reads ten synthetic link files in chunks, distributes input processing across six MPI processes, and aggregates destination-page contributions through MPI collective reductions. It includes uniform taxation and dangling-page redistribution.

The assignment specifies a damping factor of 0.8 and exactly four iterations. Two SeaWulf runs produced the same reported top-ten webpage IDs and scores. These results describe the ranking after four updates; convergence was not assessed.
