# Compilation & Installation Guide (`BUILD.md`)

`cuda-cluster-transport` is a **zero-external-dependency** CUDA C++17 codebase. It builds three executables:

| Target | Precision | Purpose |
| :--- | :---: | :--- |
| `cluster_transport_fp32` | `float` (FP32) | **Recommended** production GPU binary (~64× faster FP32 throughput on consumer RTX GPUs) |
| `cluster_transport` | `double` (FP64) | IEEE-754 double-precision binary for conservation audits and datacenter GPUs (A100/H100) |
| `cluster_transport_tests` | `double` (FP64) | Automated physics, conservation, TMEP, and I/O unit-test suite |

---

## 1. Prerequisites

- **CMake** $\ge 3.18$
- **C++17 compiler** (`g++` $\ge 9$, `clang++` $\ge 10$)
- **NVIDIA CUDA Toolkit** $\ge 11.4$ (`nvcc`) + NVIDIA GPU driver (optional — builds automatically on CPU if `nvcc` is absent or `-DUSE_CUDA=OFF` is passed)
- **Optional Python 3 analysis SDK** (`python/cluster_transport_io.py`): `numpy`, `polars` or `pandas`, `matplotlib`, `h5py`

### Checking your CUDA & GPU environment
```bash
nvidia-smi          # Verify GPU model and driver
nvcc --version      # Verify CUDA compiler (e.g. 12.x / 13.x)
cmake --version     # Must be >= 3.18
```

---

## 2. Standard GPU Build (Linux Desktop / Workstation)

```bash
git clone https://github.com/OlehSavchuk/cuda-cluster-transport.git
cd cuda-cluster-transport

# Configure (auto-detects nvcc)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# Compile all targets (or pass --target cluster_transport_fp32 for fastest build)
cmake --build build -j4
```

### Selecting Your GPU Architecture (Faster Compilation)
By default, `CMakeLists.txt` compiles fatbinaries for `SM 70, 75, 80, 86, 89, 90`. To speed up compilation by **4–5×**, pass your exact GPU architecture:

| GPU Family | `CMAKE_CUDA_ARCHITECTURES` |
| :--- | :---: |
| V100 | `70` |
| RTX 20xx / T4 | `75` |
| A100 | `80` |
| **RTX 3060 / 3070 / 3080 / 3090** | **`86`** |
| RTX 4060 / 4070 / 4080 / 4090 / L40 | `89` |
| H100 / H200 | `90` |

Example (RTX 3060):
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target cluster_transport_fp32 -j4
```

---

## 3. HPC Cluster Build (SLURM / Environment Modules)

```bash
module load cmake gcc cuda
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j8
```

---

## 4. Portable CPU-Only Build (No GPU Required)

If no NVIDIA GPU or `nvcc` is available, disable CUDA explicitly to compile the multi-threaded C++17 `std::thread` backend:

```bash
cmake -S . -B build_cpu -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF
cmake --build build_cpu -j8
```

---

## 5. Verification & First Simulation

### Run the automated verification suite
```bash
ctest --test-dir build --output-on-failure -V
# or directly:
./build/cluster_transport_tests
```

### Run a ready-to-use TOML simulation deck
```bash
# Quick 10-second verification run (20 events)
./build/cluster_transport_fp32 configs/auau_1000_cs2peak_best.toml \
  --nevents 20 --out runs/quickstart_test

# Inspect yields, <pT>, and mid-rapidity v2 in Python
python3 python/cluster_transport_io.py runs/quickstart_test
```

See [`configs/README.md`](configs/README.md) for all ready-to-run input files and the full TOML key reference.

---

## 6. Common Build Troubleshooting

- **`nvcc` not found by CMake:** pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` (or `/opt/cuda/bin/nvcc` on Arch Linux).
- **Host compiler too new for CUDA:** pass `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13` if your distro's default `g++` exceeds your CUDA version's supported host compiler.
- **Out of GPU VRAM during huge `nevents`:** reduce `--nevents` (e.g. `1000`–`5000`) or `--grid` (`56` instead of `68`).
