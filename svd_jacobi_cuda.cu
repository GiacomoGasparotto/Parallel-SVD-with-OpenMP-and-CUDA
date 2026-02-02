/**
 * @file svd_jacobi_cuda_final.cu
 * @author Giacomo Gasparotto (2156362)
 * @course Modern Computing for Physics
 *
 * @brief CUDA implementation of the One-Sided Jacobi SVD algorithm.
 *
 * This implementation is specifically optimized for the NVIDIA Jetson Nano (Maxwell Architecture)
 * and addresses the memory-bound nature of the algorithm through the following architectural optimizations:
 *
 * 1.  **Shared Memory Tiling**: Active columns are pre-loaded into shared memory (L1) 
 * to maximize data reuse and reduce high-latency Global Memory transactions 
 * during the iterative dot-product and rotation phases.
 *
 * 2.  **Binary Tree Reduction**: The dot-product summation uses a logarithmic-time \f$ O(\log N) \f$
 * reduction pattern within Shared Memory. This avoids the serialization penalties of 
 * atomic operations and ensures efficient parallel summation within thread blocks.
 *
 * 3.  **Coalesced Memory Access**: The data layout (Column-Major) and thread indexing are 
 * designed to ensure that threads within a warp access contiguous memory addresses, 
 * maximizing the effective memory bandwidth usage.
 *
 * 4.  **Granular Profiling**: The application utilizes CUDA Events to strictly isolate 
 * and measure the PCIe transfer overhead (Host-to-Device / Device-to-Host) versus 
 * the actual GPU kernel computation time.
 *
 * @benchmark Outputs:
 * - Singular Values ("svd_data/*.dat")
 * - Execution Times Breakdown (H2D, Compute, D2H) ("time_data/*.dat")
 * - Reconstruction Frobenius Errors ("errors_data/*.dat")
 */

// Including libraries
# include <stdio.h>
# include <stdlib.h>
# include <math.h>
# include <cuda_runtime.h>

// Matrices parameters
# define N_ROWS 1024
# define N_COLS 512
# define N_MATRICES 5

// One-sided Jacobi SVD parameters
# define TOL 1e-3f       // Convergence tolerance
# define MAX_SWEEPS 20   // Max sweeps 

// CUDA parameter
# define THREADS_PER_BLOCK 256

// Macro for safe CUDA error handling
inline cudaError_t checkCuda(cudaError_t result) {
  if (result != cudaSuccess) {
    fprintf(stderr, "CUDA Runtime Error: %s\n", cudaGetErrorString(result));
    exit(EXIT_FAILURE);
  }
  return result;
}

/**
 * @brief Performs a parallel reduction (Sum) within a thread block using Shared Memory.
 * * @note OPTIMIZATION: Tree Reduction
 * Instead of using "atomicAdd" which serializes execution, we use a binary tree reduction
 * pattern in Shared Memory. This reduces the complexity from O(N) to O(log N).
 * * @param val The partial sum computed by the calling thread.
 * @return float The total sum of "val" across all threads in the block (broadcast to thread 0).
 */
__device__ float blockReduceSum(float val) {
    // Static shared memory for reduction
    __shared__ float shared[1024]; 
    
    int tid = threadIdx.x;
    shared[tid] = val;
    __syncthreads();

    // Tree reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    
    // Result is in thread 0
    return shared[0];
}

/**
 * @brief Kernel to compute Jacobi Rotation for a pair of columns (p, q).
 * 
 * @param A Global memory pointer to the input matrix.
 * @param V Global memory pointer to matrix V.
 * @param idx Current column indices.
 * @param nrows Number of rows.
 * @param ncols Number of columns.
 * @param converged Flag to signal if any rotation occurred.
 */
__global__ void jacobi_step(float *A, float *V, int *idx, int nrows, int ncols, int *converged) {
    
    // Identify column pair (p, q)
    int bid = blockIdx.x;
    int tid = threadIdx.x;

    // Map block to a pair of columns
    int p = idx[bid];
    int q = idx[ncols - 1 - bid];
    if (p > q) {int t = p; p = q; q = t;} // ensure order

    // Setup Shared Memory
    // Dynamically allocated shared memory 
    extern __shared__ float cache[];
    float *col_p = &cache[0];
    float *col_q = &cache[nrows];

    // Shared variables for dot product results
    __shared__ float app, aqq, apq;

    // Load Global -> Shared
    // Coalesced access: threads read contiguous addresses
    for (int i=tid; i<nrows; i+=blockDim.x) {
        col_p[i] = A[p*nrows+i];
        col_q[i] = A[q*nrows+i];
    }
    __syncthreads(); // wait for the loading completion

    // Compute dot products
    float my_app = 0.0f;
    float my_aqq = 0.0f;
    float my_apq = 0.0f;

    for (int k = tid; k < nrows; k += blockDim.x) {
        float val_p = col_p[k]; // Read from shared memory
        float val_q = col_q[k]; // Read from shared memory
        my_app += val_p*val_p;
        my_aqq += val_q*val_q;
        my_apq += val_p*val_q;
    }

    // Parallel Reduction
    // Reduce partial sums from all threads to obtain final scalar products
    float temp_sum = blockReduceSum(my_app);
    if (tid == 0) app = temp_sum;
    __syncthreads(); 

    temp_sum = blockReduceSum(my_aqq);
    if (tid == 0) aqq = temp_sum;
    __syncthreads();

    temp_sum = blockReduceSum(my_apq);
    if (tid == 0) apq = temp_sum;
    __syncthreads();

    // Compute Rotation Angle (Thread 0 only)
    __shared__ float c, s;
    __shared__ bool rotation;

    if (tid==0) {
        rotation = false;

        // Convergence check 
        float limit = (apq*apq) / (app*aqq);
        float TOL2 = TOL*TOL;

        if (limit > TOL2) {
            // Compute Jacobi parameters
            float tau = (aqq-app) / (2.0f*apq);
            float t, t1, t2;
            t1 = -tau + sqrtf(1.0f + tau*tau);
            t2 = -tau - sqrtf(1.0f + tau*tau); 
            t = (fabsf(t1) < fabsf(t2)) ? t1 : t2;
            
            c = 1.0f / sqrtf(1.0f + t*t);
            s = c * t;

            rotation = true;
            *converged = 0; // Reset convergence flag
            }
        
    }
    __syncthreads(); // wait for c and s computation

    // Apply rotation
    if (rotation) {
        // Update A in shared memory
        for (int i = tid; i < nrows; i += blockDim.x) {
            float val_p = col_p[i];
            float val_q = col_q[i];
            
            float new_p = c*val_p - s*val_q;
            float new_q = s*val_p + c*val_q;

            // Write back to Global memory (Coalesced)
            A[p*nrows + i] = new_p;
            A[q*nrows + i] = new_q;
        }

        // Update Matrix V in Global memory
        for (int i = tid; i < ncols; i += blockDim.x) {
            float val_Vp = V[p*ncols + i];
            float val_Vq = V[q*ncols + i];

            V[p*ncols + i] = c*val_Vp - s*val_Vq;
            V[q*ncols + i] = s*val_Vp + c*val_Vq;
        }
    }
}

/**
 * @brief Updates column indices for the Round Robin scheduling.
 * Done on device to avoid latency for such a small operation.
 * * Shifts the array "idx" cyclically, keeping the first element fixed, 
 * to generate the pairing for the next round.
 * 
 * @param idx Pointer to indeces list.
 * @param ncols Number of columns
 */
__global__ void scheduling(int *idx, int ncols) { 
    int tidx = threadIdx.x;
    if (tidx == 0) {
        int temp = idx[1];
        // Shift left
        for (int i = 1; i < ncols-1; i++) {
            idx[i] = idx[i+1];
        }
        idx[ncols - 1] = temp;
    }
}

/**
 * @brief Extracts Singular Values (Norm of columns) and normalizes A to get U.
 * * After convergence, the columns of A are orthogonal but not normalized.
 * Their norms correspond to the singular values (Sigma), and normalizing them yields U.
 * 
 * @param A Pointer to the input matrix.
 * @param S Pointer to the output array with singular values.
 * @param nrows Number of rows of the matrix.
 * @param ncols Number of columns of th matrix.
 */
__global__ void extract_svd(float *A, float *S, int nrows, int ncols) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= ncols) return;

    // Compute Norm
    float sum = 0.0f;
    for (int i = 0; i < nrows; i++) {
        float val = A[id*nrows + i];
        sum += val * val;
    }
    float sigma = sqrtf(sum);
    S[id] = sigma;

    // Normalize Column 
    float inv_sigma = 1.0f/sigma;
    for (int i = 0; i < nrows; i++) {
        A[id*nrows + i] *= inv_sigma;
    }
}

/**
 * @brief Initializes Matrix V as an Identity Matrix.
 * V accumulates the Jacobi rotations to form the Right Singular Vectors.
 * 
 * @param Vt Pointer to the output matrix Vt.
 * @param ncols Number of columns of th matrix.
 */
__global__ void init_Vt(float *Vt, int ncols) {
    int idrow = blockIdx.x * blockDim.x + threadIdx.x;
    int idcol = blockIdx.y * blockDim.y + threadIdx.y;

    if (idrow < ncols && idcol < ncols) {
        Vt[idcol*ncols + idrow] = (idrow == idcol)? 1.0f : 0.0f;
    }
}

/**
 * @brief Validation Kernel: Computes Reconstruction Error.
 * Computes the Frobenius error.
 * Each thread computes one element of the reconstructed matrix.
 * 
 * @param U Pointer to the output matrix U.
 * @param S Pointer to the output array with singular values.
 * @param V Pointer to the output matrix Vt.
 * @param OrigA Pointer to the original matrix A.
 * @param Diffs Pointer to the vector to store differences.
 * @param nrows Number of rows of the matrix.
 * @param ncols Number of columns of th matrix.
 */
__global__ void reconstruction_kernel(float *U, float *S, float *V, float *OrigA, float *Diffs, int rows, int cols) {
    int idrow = blockIdx.x * blockDim.x + threadIdx.x; 
    int idcol = blockIdx.y * blockDim.y + threadIdx.y; 

    if (idrow < rows && idcol < cols) {
        float reconstruction_val = 0.0f;
        // Matrix Multiplication
        for (int k = 0; k < cols; k++) {
            reconstruction_val += U[k*rows + idrow] * S[k] * V[k*cols + idcol];
        }

        float original = OrigA[idcol*rows + idrow]; 
        float diff = original - reconstruction_val;
        Diffs[idcol*rows + idrow] = diff*diff;
    }
}

int main() {
    
    // Generate dynamic filenames
    char filename_dataset[64];
    char filename_svd[64];
    char filename_time[64];
    char filename_errors[64]; 
    char f_htod[64], f_comp[64], f_dtoh[64];

    // Main Output Files
    sprintf(filename_dataset, "dataset_%d.dat", N_ROWS);
    sprintf(filename_svd, "svd_jacobi_cuda_%d.dat", N_ROWS);
    sprintf(filename_time, "tsvd_jacobi_cuda_%d.dat", N_ROWS);
    sprintf(filename_errors, "errors_jacobi_cuda_%d.dat", N_ROWS); 

    // Timing Files
    sprintf(f_htod, "times_h2d_cuda_%d.dat", N_ROWS);
    sprintf(f_comp, "times_comp_cuda_%d.dat", N_ROWS);
    sprintf(f_dtoh, "times_d2h_cuda_%d.dat", N_ROWS);

    // Open Files
    FILE *ifile = fopen(filename_dataset, "rb");
    if (!ifile) {
        ifile = fopen("dataset.dat", "rb");
        if (!ifile) { perror("Error opening dataset file"); return EXIT_FAILURE; }
    }

    // Ouput files
    FILE *sfile = fopen(filename_svd, "wb");
    FILE *tfile = fopen(filename_time, "wb");
    FILE *efile = fopen(filename_errors, "wb"); 
    FILE *file_h2d  = fopen(f_htod, "wb");
    FILE *file_comp = fopen(f_comp, "wb");
    FILE *file_d2h  = fopen(f_dtoh, "wb");

    if (!sfile || !tfile || !file_h2d) { perror("Error creating output files"); return EXIT_FAILURE; }

    // Host variables allocation
    float *hA = (float*)malloc(N_ROWS * N_COLS * sizeof(float));
    float *hSIGMA = (float*)malloc(N_COLS * sizeof(float));
    float *hU = (float*)malloc(N_ROWS * N_COLS * sizeof(float));
    float *hVt = (float*)malloc(N_COLS * N_COLS * sizeof(float));
    int *hplayer_idx = (int*)malloc(N_COLS * sizeof(int));
    float *hDiffs = (float*)malloc(N_ROWS * N_COLS * sizeof(float));
    
    double *hTimes = (double*)malloc(N_MATRICES * sizeof(double));
    double *hErrors = (double*)malloc(N_MATRICES * sizeof(double)); 

    double *t_h2d_arr  = (double*)malloc(N_MATRICES * sizeof(double));
    double *t_comp_arr = (double*)malloc(N_MATRICES * sizeof(double));
    double *t_d2h_arr  = (double*)malloc(N_MATRICES * sizeof(double));

    // Device variables allocation
    float *dA, *dVt, *dSIGMA, *dOriginalA, *dDiffs;
    int *dplayer_idx, *dconverged;

    checkCuda(cudaMalloc((void**)&dA,     N_ROWS*N_COLS * sizeof(float)));
    checkCuda(cudaMalloc((void**)&dOriginalA, N_ROWS*N_COLS * sizeof(float))); 
    checkCuda(cudaMalloc((void**)&dDiffs, N_ROWS*N_COLS * sizeof(float))); 
    checkCuda(cudaMalloc((void**)&dVt,    N_COLS*N_COLS * sizeof(float)));
    checkCuda(cudaMalloc((void**)&dSIGMA, N_COLS*sizeof(float)));
    checkCuda(cudaMalloc((void**)&dplayer_idx, N_COLS * sizeof(int)));
    checkCuda(cudaMalloc((void**)&dconverged, sizeof(int)));

    // Define and create CUDA events
    cudaEvent_t start_htod, stop_htod;
    cudaEvent_t start_comp, stop_comp;
    cudaEvent_t start_dtoh, stop_dtoh;
    
    cudaEventCreate(&start_htod); cudaEventCreate(&stop_htod);
    cudaEventCreate(&start_comp); cudaEventCreate(&stop_comp);
    cudaEventCreate(&start_dtoh); cudaEventCreate(&stop_dtoh);

    // Kernel Configuration 
    // Jacobi Grid: One block per pair of columns
    dim3 grid(N_COLS/2);
    dim3 block(THREADS_PER_BLOCK);

    // Dynamic shared memory size
    size_t shared_memory_size = 2*N_ROWS*sizeof(float);

    // Vt initialization grid
    dim3 block_Vt(16, 16);
    dim3 grid_Vt((N_COLS+15)/16, (N_COLS+15)/16);

    // Reconstruction grid
    dim3 block_Rec(32, 32);
    dim3 grid_Rec((N_ROWS+31)/32, (N_COLS+31)/32);

    printf("\n=== CUDA Jacobi SVD Benchmark ===\n");
    printf("Matrix: %dx%d | Block Size: %d\n", N_ROWS, N_COLS, THREADS_PER_BLOCK);
    printf("Transfer Overhead Analysis ENABLED.\n\n");
    
    double total_svd_time = 0.0;

    // Loop over all matrices in the datased
    for (int n=0; n<N_MATRICES; n++) {

        // Read Matrix
        if (fread(hA, sizeof(float), N_ROWS*N_COLS, ifile) != N_ROWS*N_COLS) break;
        
        // Record host to device event
        cudaEventRecord(start_htod, 0);

        init_Vt<<<grid_Vt, block_Vt>>>(dVt, N_COLS);
        for (int i=0; i<N_COLS; i++) hplayer_idx[i] = i; 

        // Copy data from Host to device
        checkCuda(cudaMemcpy(dA, hA, N_ROWS*N_COLS*sizeof(float), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(dOriginalA, hA, N_ROWS*N_COLS*sizeof(float), cudaMemcpyHostToDevice)); 
        checkCuda(cudaMemcpy(dplayer_idx, hplayer_idx, N_COLS * sizeof(int), cudaMemcpyHostToDevice));

        // Record host to device event
        cudaEventRecord(stop_htod, 0);

        // Measure GPU computing time
        cudaEventRecord(start_comp, 0);

        int sweep = 0;
        int hconverged = 0;

        while (sweep < MAX_SWEEPS) {

            // Optimistic convergence assumption
            hconverged = 1;
            checkCuda(cudaMemcpy(dconverged, &hconverged, sizeof(int), cudaMemcpyHostToDevice));

            // Round Robin Sweep
            for (int round=0; round<N_COLS; round++) {
                // Execute Jacobi Rotations
                jacobi_step<<<grid, block, shared_memory_size>>>(dA, dVt, dplayer_idx, N_ROWS, N_COLS, dconverged);
                // Rotate Schedule
                scheduling<<<1, 1>>>(dplayer_idx, N_COLS);
                
                // Watchdog prevention (always deactivated)
                // if(round%32==0) cudaDeviceSynchronize();
            }

            cudaDeviceSynchronize();
            checkCuda(cudaMemcpy(&hconverged, dconverged, sizeof(int), cudaMemcpyDeviceToHost));

            sweep++;
            if (hconverged==1) break;
        }

        // Extract Sigma and Normalize U
        extract_svd<<<(N_COLS+THREADS_PER_BLOCK-1)/THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(dA, dSIGMA, N_ROWS, N_COLS);
        
        // Stop record the GPU computing time
        cudaEventRecord(stop_comp, 0);

        // Record device to host event
        cudaEventRecord(start_dtoh, 0);

        checkCuda(cudaMemcpy(hSIGMA, dSIGMA, N_COLS * sizeof(float), cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(hU, dA, N_ROWS*N_COLS * sizeof(float), cudaMemcpyDeviceToHost)); 
        checkCuda(cudaMemcpy(hVt, dVt, N_COLS*N_COLS * sizeof(float), cudaMemcpyDeviceToHost));
        
        // Record device to host event
        cudaEventRecord(stop_dtoh, 0);
        cudaEventSynchronize(stop_dtoh);

        // Compute and store timings
        float time_htod, time_comp, time_dtoh;
        cudaEventElapsedTime(&time_htod, start_htod, stop_htod);
        cudaEventElapsedTime(&time_comp, start_comp, stop_comp);
        cudaEventElapsedTime(&time_dtoh, start_dtoh, stop_dtoh);
        
        float time_total = time_htod + time_comp + time_dtoh;
        hTimes[n] = time_total/1000.0; 
        total_svd_time += hTimes[n];

        t_h2d_arr[n] = time_htod/1000.0;
        t_comp_arr[n] = time_comp/1000.0;
        t_d2h_arr[n] = time_dtoh/1000.0;

        // Compute reconstruction error
        reconstruction_kernel<<<grid_Rec, block_Rec>>>(dA, dSIGMA, dVt, dOriginalA, dDiffs, N_ROWS, N_COLS);
        checkCuda(cudaGetLastError());
        checkCuda(cudaMemcpy(hDiffs, dDiffs, N_ROWS * N_COLS * sizeof(float), cudaMemcpyDeviceToHost));

        double reconstruction_error = 0.0;
        for (int i = 0; i < N_ROWS * N_COLS; i++) {
            reconstruction_error += hDiffs[i];
        }
        reconstruction_error = sqrt(reconstruction_error);
        hErrors[n] = reconstruction_error; 

        // Print Report
        printf("Matrix %d/%d Singular Values: [ ", n+1, N_MATRICES);
        for (int i = 0; i < 5; i++) {
            printf("%.4f ", hSIGMA[i]);
        }
        printf("... ]\n");

        printf("SVD computed in %.6f seconds (Sweeps: %d).\n", hTimes[n], sweep);
        printf("  [H2D: %.2f ms] [Comp: %.2f ms] [D2H: %.2f ms]\n", time_htod, time_comp, time_dtoh);
        printf("Reconstruction Frobenius error: %e\n\n", reconstruction_error);

        fwrite(hSIGMA, sizeof(float), N_COLS, sfile);
    }

    // Save all data
    fwrite(hTimes, sizeof(double), N_MATRICES, tfile);
    fwrite(hErrors, sizeof(double), N_MATRICES, efile); 
    fwrite(t_h2d_arr, sizeof(double), N_MATRICES, file_h2d);
    fwrite(t_comp_arr, sizeof(double), N_MATRICES, file_comp);
    fwrite(t_d2h_arr, sizeof(double), N_MATRICES, file_d2h);
    
    printf("\nSingular values saved to '%s'\n", filename_svd);
    printf("Total SVD time: %.6f seconds\n", total_svd_time);
    printf("Average time per matrix: %.6f seconds\n\n", total_svd_time/N_MATRICES);

    // Cleanup
    free(hA); free(hSIGMA); free(hplayer_idx); free(hDiffs); free(hU); free(hVt);
    free(hTimes); free(hErrors); free(t_h2d_arr); free(t_comp_arr); free(t_d2h_arr);

    cudaFree(dA); cudaFree(dOriginalA); cudaFree(dDiffs); 
    cudaFree(dVt); cudaFree(dSIGMA); cudaFree(dplayer_idx); cudaFree(dconverged);
    
    fclose(ifile); fclose(sfile); fclose(tfile); fclose(efile); 
    fclose(file_h2d); fclose(file_comp); fclose(file_d2h);

    cudaEventDestroy(start_htod); cudaEventDestroy(stop_htod);
    cudaEventDestroy(start_comp); cudaEventDestroy(stop_comp);
    cudaEventDestroy(start_dtoh); cudaEventDestroy(stop_dtoh);

    return 0;
}