#!/usr/bin/env python3

"""AMS 598 Project 2: PageRank using MapReduce and MPI."""

import os
from itertools import islice  # read a limited number of additional lines from a file
from tempfile import TemporaryDirectory  # create a temporary folder and remove it on normal exit

import numpy as np
from mpi4py import MPI


DATA_DIR = "/gpfs/projects/AMS598/projects2026_data/project2_data"  # path to the input data directory
WORK_DIR = "/gpfs/projects/AMS598/class2026/kai_li/project2_work"  # parent directory for temporary chunks
N_FILES = 10  # number of input files, named data1.txt through data10.txt
BETA = 0.8  # probability of following a link rather than using taxation
N_ITERATIONS = 4  # number of PageRank map/reduce updates
TOP_N = 10  # maximum number of webpages to print
CHUNK_SIZE = 1000000  # maximum number of link rows read into memory at once

comm = MPI.COMM_WORLD  # communicator containing all processes in this MPI run
rank = comm.Get_rank()  # this process's identifier: 0, ..., size - 1; not a webpage's PageRank
size = comm.Get_size()  # number of processes specified by the MPI launch command


def prepare_data(work_dir):
    """Read assigned files and calculate the global page set and outdegrees."""
    chunk_files = []  # paths of the binary chunks created by this process
    local_max_id = 0  # largest webpage ID encountered in this process's assigned files

    # With six processes, rank 0 reads files 1 and 7, rank 1 reads files 2 and 8,
    # rank 2 reads files 3 and 9, rank 3 reads files 4 and 10, rank 4 reads file 5, and rank 5 reads file 6.
    # Every process runs this function; its rank determines its assigned files.
    for file_id in range(rank + 1, N_FILES + 1, size):
        with open(f"{DATA_DIR}/data{file_id}.txt", "r") as stream:
            chunk_id = 0
            while True:
                lines = list(islice(stream, CHUNK_SIZE))  # read up to CHUNK_SIZE more lines
                if not lines:
                    break  # finish this file and continue to the next assigned file

                # Each row is one directed link: source page, destination page.
                edges = np.loadtxt(lines, delimiter=",", dtype=np.int64, ndmin=2)
                del lines  # release the reference to the text list after converting it to numbers
                local_max_id = max(local_max_id, int(edges.max()))  # check IDs in both columns

                # Save numeric chunks so the four iterations do not repeatedly parse the text files.
                chunk_file = f"{work_dir}/data{file_id}_chunk{chunk_id}.npy"
                np.save(chunk_file, edges)
                chunk_files.append(chunk_file)
                chunk_id += 1

    max_id = comm.allreduce(local_max_id, op=MPI.MAX)  # give every process the largest ID across all files

    # Original webpage ID v is stored at array index v, so the length must be max_id + 1.
    # If the IDs are 1 through N, index 0 is unused. Gaps in the IDs also leave unused positions.
    outdegree = np.zeros(max_id + 1, dtype=np.int64)  # outgoing-link count at each webpage ID
    present = np.zeros(max_id + 1, dtype=np.uint8)  # compact integer flags: 1 for present, 0 for absent

    for chunk_file in chunk_files:
        edges = np.load(chunk_file)
        outdegree += np.bincount(edges[:, 0], minlength=max_id + 1)  # count and accumulate source IDs
        present[edges.ravel()] = 1  # flatten both columns and mark every observed webpage ID

    # All processes call these collectives in the same order, including processes with no assigned files.
    comm.Allreduce(MPI.IN_PLACE, outdegree, op=MPI.SUM)  # replace local counts with global counts on every process
    comm.Allreduce(MPI.IN_PLACE, present, op=MPI.MAX)  # mark a page present if any process observed it

    return chunk_files, outdegree, present.astype(bool)  # return local paths, global counts, and a True/False page mask


def pagerank(chunk_files, outdegree, present):
    """Perform four MapReduce updates with taxation and dangling-page handling."""
    n_pages = int(present.sum())  # count actual webpages; unused array positions do not count
    scores = np.zeros(len(outdegree), dtype=np.float64)  # allocate one score position per possible page ID
    scores[present] = 1.0 / n_pages  # initialize existing pages uniformly; absent positions remain zero

    has_outlinks = outdegree > 0  # True at page IDs whose outgoing-link count is positive
    dangling = present & ~has_outlinks  # existing pages AND NOT has_outlinks; exclude absent IDs
    contribution_per_link = np.zeros_like(scores)
    incoming = np.zeros_like(scores)

    for _ in range(N_ITERATIONS):
        # Map: each source page divides its OLD rank among its outgoing links.
        # Outdegrees do not change, so positions excluded by where retain their initial zeros.
        np.divide(
            scores,  # previous iteration's PageRank values
            outdegree,  # number of outgoing links from each page
            out=contribution_per_link,  # write into the existing array instead of allocating a new one
            where=has_outlinks,  # divide only where outdegree is positive; other positions retain their values
        )
        incoming.fill(0.0)  # clear the preceding iteration's totals before accumulating this process's contributions

        for chunk_file in chunk_files:
            edges = np.load(chunk_file)
            sources = edges[:, 0]  # source webpage ID for each link row
            destinations = edges[:, 1]  # destination webpage ID for each link row

            # Group by destination ID and sum the contribution carried by each link.
            incoming += np.bincount(
                destinations,  # use each destination page ID as an output-array position
                weights=contribution_per_link[sources],  # look up PR_old(source) / outdegree(source) for each link
                minlength=len(scores),  # include every possible page-ID position in the returned array
            )

        comm.Allreduce(MPI.IN_PLACE, incoming, op=MPI.SUM)  # sum matching destination positions across all processes

        # Every process already has the complete old score vector; another MPI sum would count this mass repeatedly.
        dangling_mass = scores[dangling].sum()  # total old PageRank of existing pages without outgoing links

        # PR_new(v) = (1-beta)/N + beta * (incoming(v) + dangling_mass/N).
        scores[:] = BETA * incoming  # replace the old scores with the damped incoming-link contributions
        scores[present] += ((1.0 - BETA) / n_pages + BETA * dangling_mass / n_pages)

    return scores  # every process returns the same global score vector after four updates


if __name__ == "__main__":  # each MPI process executes this block when the script is launched
    os.makedirs(WORK_DIR, exist_ok=True)  # create the parent work directory if it does not already exist

    with TemporaryDirectory(prefix=f"rank{rank}_", dir=WORK_DIR) as work_dir:
        chunk_files, outdegree, present = prepare_data(work_dir)

        scores = pagerank(chunk_files, outdegree, present)

        if rank == 0:  # rank 0 also computed above; only this process sorts and prints the final results
            page_ids = np.flatnonzero(present)  # recover the original IDs of existing pages; exclude unused positions
            order = np.lexsort((page_ids, -scores[page_ids]))  # sort by decreasing score, then increasing page ID
            top_pages = page_ids[order[:TOP_N]]  # convert the first TOP_N sorted positions back to webpage IDs

            print(f"Top {len(top_pages)} webpages after {N_ITERATIONS} iterations")
            print(f"{'position':>8} {'webpage':>12} {'pagerank':>20}")
            for position, page_id in enumerate(top_pages, start=1):
                print(f"{position:8d} {page_id:12d} {scores[page_id]:20.12e}")
