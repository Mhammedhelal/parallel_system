# ─────────────────────────────────────────────────────────────────────────────
# Makefile – Parallel System (MPI + OpenMP + optional CUDA bonus)
# ─────────────────────────────────────────────────────────────────────────────
# Usage:
#   make            – build main system
#   make run        – build and run (10 processes)
#   make cuda       – build CUDA bonus worker (requires CUDA toolkit)
#   make cuda_cpu   – build CUDA worker with CPU fallback (no GPU needed)
#   make clean      – remove all built binaries and temp files
# ─────────────────────────────────────────────────────────────────────────────

CXX      = mpic++
NVCC     = nvcc
CXXFLAGS = -std=c++17 -O2 -fopenmp -Wall
NP       = 10

# OpenMPI root flag (set if running as root)
MPI_ROOT_FLAGS = OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
MPI_RUN_FLAGS  = --mca plm_rsh_agent "" --oversubscribe

TARGET        = parallel_system
CUDA_TARGET   = cuda_matrix_worker
SRC           = parallel_system.cpp
CUDA_SRC      = cuda_matrix_worker.cu

.PHONY: all run cuda cuda_cpu clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $<
	@echo "Built $(TARGET)"

run: all
	OMP_NUM_THREADS=4 $(MPI_ROOT_FLAGS) \
	  mpirun $(MPI_RUN_FLAGS) -np $(NP) ./$(TARGET)

# CUDA bonus (requires NVIDIA GPU + CUDA toolkit)
cuda: $(CUDA_SRC)
	$(NVCC) -std=c++17 -O2 -Xcompiler "-fopenmp" \
	  $$(mpic++ --showme:compile) $$(mpic++ --showme:link) \
	  -o $(CUDA_TARGET) $<
	@echo "Built $(CUDA_TARGET) (GPU mode)"

# CPU fallback for CUDA bonus (no GPU required)
cuda_cpu: $(CUDA_SRC)
	$(CXX) $(CXXFLAGS) -DUSE_CPU_FALLBACK -x c++ -o $(CUDA_TARGET) $<
	@echo "Built $(CUDA_TARGET) (CPU fallback mode)"

clean:
	rm -f $(TARGET) $(CUDA_TARGET) \
	      input_lines.txt even_lines.txt odd_lines.txt
