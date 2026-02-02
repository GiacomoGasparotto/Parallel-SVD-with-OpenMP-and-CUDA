# One-Sided Jacobi SVD

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Language](https://img.shields.io/badge/C-OpenMP-blue)
![Language](https://img.shields.io/badge/CUDA-C++-green)
![Platform](https://img.shields.io/badge/Apple_M2-Jetson_Nano-orange)

High-performance implementation of the **One-Sided Jacobi SVD algorithm** for rectangular matrices.
This project compares two parallel architectures: a modern multi-core CPU (**Apple M2**) using **OpenMP** and an embedded GPU (**NVIDIA Jetson Nano**) using **CUDA**.

---

##  Key Optimizations

Both implementations utilize **Column-Major Order** to ensure cache alignment (CPU) and memory coalescing (GPU).

### CPU (OpenMP on Apple M2)
* **Parallel region Hoisting:** Thread creation is moved outside the convergence loop to eliminate Fork-Join overhead.
* **SIMD vectorization:** Exploits vectorization for dot products and rotations (`#pragma omp simd`).
* **Dynamic scheduling:** Handles workload imbalance between orthogonal and non-orthogonal column pairs.

![CPU Optimization]``(img/openmp_code.png)``

### GPU (CUDA on Jetson Nano)
* **Host-Device Hybrid Model:** CPU handles Round-Robin synchronization to avoid global barrier deadlocks on the GPU.
* **Memory Coalescing:** Threads access contiguous memory addresses, achieving ~40% of theoretical peak bandwidth.
* **Shared Memory Tiling:** Active columns are pre-loaded into L1 Cache (Shared Memory) to hide DRAM latency.
* **Binary Tree Reduction:** Performs log-time parallel reduction in Shared Memory for dot products.

![CUDA Architecture]``(img/cuda_architecture.png)``

---

## Performance

* **Accuracy:** Relative error is negligible compared to the LAPACK baseline.
* **Scalability:** OpenMP scales linearly up to 4 threads (M2 Performance Cores). CUDA effectively hides latency on larger matrices ($2048 \times 1024$), where computation dominates over PCIe transfer time.

![Benchmarks]``(img/benchmark_results.png)``