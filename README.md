# Parallel System — MPI + OpenMP (+ CUDA bonus)

## Overview

This project implements a parallel pipeline using **MPI** (message passing between
processes) and **OpenMP** (multi-threading within each process).

```
Rank 0  ─ Master        sends tasks ──► collects all results
Rank 1  ─ Int Worker    Power-of-4                      (OpenMP)
Rank 2  ─ Str Worker    Count Vowels                    (OpenMP)
Rank 3  ─ File Worker   Split even/odd lines            (OpenMP)
Rank 4  ─ Matrix Coord  distributes rows to Ranks 5-9
Rank 5–9 ─ Sub-workers  element-wise A+B matrix chunk   (OpenMP)
```

## Prerequisites

| Tool        | Version       | Install                          |
|-------------|---------------|----------------------------------|
| g++         | ≥ 9           | `apt install g++`                |
| Open MPI    | ≥ 4           | `apt install openmpi-bin libopenmpi-dev` |
| OpenMP      | bundled with GCC | (no separate install needed)  |

## Build & Run

```bash
# 1. Build
make

# 2. Run (10 processes, 4 OpenMP threads each)
make run

# ── OR manually ──────────────────────────────────────────────────────────────
OMP_NUM_THREADS=4 mpirun -np 10 ./parallel_system

# If running as root (e.g. in Docker):
OMP_NUM_THREADS=4 \
  OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
  mpirun --mca plm_rsh_agent "" --oversubscribe -np 10 ./parallel_system
```


## Output Files

| File             | Description                             |
|------------------|-----------------------------------------|
| `input_lines.txt`| Auto-generated 20-line input file       |
| `even_lines.txt` | Lines at indices 0, 2, 4, … (0-indexed) |
| `odd_lines.txt`  | Lines at indices 1, 3, 5, …             |

## Key Design Decisions

- **`MPI_THREAD_FUNNELED`** — only the main thread calls MPI, OpenMP threads
  do pure computation. Safe and portable across all MPI implementations.
- **Matrix distribution** — Rank 4 splits the 50 rows evenly across 5
  sub-workers (10 rows each = 500 doubles per worker). Each sub-worker uses
  OpenMP to parallelise its chunk.
- **String operations** — vowel count use
  `#pragma omp parallel for reduction` for correctness without locks.
- **File processing** — line classification runs in parallel; the final
  file write is sequential (file I/O is not thread-safe by default).
