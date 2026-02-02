/**
 * @file svd_jacobi_omp.c
 * @author Giacomo Gasparotto (2156362)
 * @course Modern Computing for Physics
 *
 * @brief OpenMP implementation of the One-Sided Jacobi SVD algorithm.
 *
 * This implementation exploits the inherent parallelism of the Jacobi method to maximize 
 * throughput on a multi-core CPU (specifically optimized for Apple Silicon M2) through several 
 * architectural optimizations:
 *
 * 1. **Parallel Region Hoisting**: The OpenMP parallel region is established once outside 
 * the convergence loop. This eliminates the significant overhead of repeated thread 
 * creation and destruction (Fork-Join model) at every sweep.
 * 2. **SIMD Vectorization**: Inner loops (dot products and rotations) utilize `#pragma omp simd` 
 * to leverage hardware vector units (NEON/AVX), processing multiple elements per clock cycle.
 * 3. **Memory Alignment**: Data structures are allocated on 64-byte boundaries (`posix_memalign`) 
 * to ensure optimal cache line usage and enable aligned vector instructions.
 * 4. **Lock-Free Synchronization**: Heavy mutexes are replaced with lightweight atomic operations 
 * and implicit barriers to minimize thread contention and latency.
 *
 * @benchmark Outputs:
 * - Singular Values ("svd_jacobi_omp_*.dat")
 * - Execution Times ("tsvd_jacobi_omp_*.dat")
 * - Reconstruction Errors ("errors_jacobi_omp_*.dat")
 */

// Including libraries
# include <stdio.h>
# include <stdlib.h>
# include <time.h>
# include <math.h>
# include <omp.h>

// Matrices parameters
# define N_ROWS 2048
# define N_COLS 1024
# define N_MATRICES 5

// One-sided Jacobi SVD parameters
# define TOL 1e-3f       // Convergence tolerance
# define MAX_SWEEPS 20   // Max sweeps

/**
 * @brief Computes the dot product between two columns of a matrix.
 * 
 * @param A Pointer to the input matrix.
 * @param nrows Number of rows of the matrix.
 * @param p First matrix column.
 * @param q Second matrix column.
 */
static inline float dot_product(float *A, int nrows, int p, int q) { 
    float sum = 0.0f;
    // Use SIMD instructions to vectorize the sum reduction
    // 'aligned' tells the compiler memory starts at 64-byte boundary for speed
    #pragma omp simd reduction(+:sum) aligned(A:64)
    for (int i=0; i<nrows; i++) {
        sum += A[p*nrows + i] * A[q*nrows + i];
    }
    return sum;
}

/**
 * @brief Function to implement a Jacobi rotation: A'=A*J(p, q, theta).
 * 
 * @param A Pointer to the input matrix.
 * @param nrows Number of rows of the matrix.
 * @param p First matrix column.
 * @param q Second matrix column.
 * @param c Cosine of the rotation angle.
 * @param s Sine of the rotation angle.
 */
static inline void J(float *A, int nrows, int p, int q, float c, float s) { 
    // Apply the rotation to columns p and q using SIMD vectorization
    #pragma omp simd aligned(A:64)
    for (int i=0; i<nrows; i++) {
        float new_p = A[p*nrows + i];
        float new_q = A[q*nrows + i];

        // Update values based on rotation matrix
        A[p*nrows + i] = c*new_p - s*new_q;
        A[q*nrows + i] = s*new_p + c*new_q;
    }
}

/**
 * @brief Function to perform the Jacobi algorithm.
 * 
 * @param A Pointer to the input matrix.
 * @param Vt Pointer to the output matrix Vt.
 * @param S Pointer to the output array with singular values.
 * @param U Pointer to the output matrix U.
 * @param nrows Number of rows of the matrix.
 * @param ncols Number of columns of the matrix.
 */
int jacobi(float *A, float *Vt, float *S, float *U, int nrows, int ncols) { 

    // Initialize Vt to Id matrix
    #pragma omp parallel for
    for (int i=0; i<ncols; i++) {
        for (int j=0; j<ncols; j++) Vt[j*ncols + i] = (i==j)? 1.0f : 0.0f;
    }
    
    // Initialize U (Copy A)
    #pragma omp parallel for
    for (int i=0; i<nrows*ncols; i++) U[i] = A[i];

    // Setup Round Robin indices array
    int *player_idx = (int*)malloc(ncols * sizeof(int));
    for(int i=0; i<ncols; i++) player_idx[i] = i;
    
    int sweep = 0;
    float TOL2 = TOL*TOL; 
    int has_rotated = 0;
    int converged = 0;

    # pragma omp parallel // create a parallel region
    {
        // Loop over until the max value of sweep is reached or until convergence
        // Convergence is achieved when two columns are orthogonal, up to a tolerance TOL
        while (sweep < MAX_SWEEPS && !converged) {

            #pragma omp single // Onlyone thread execute this operation
            has_rotated = 0;

            // Round robin
            // Loop over all the pairs of columns
            for (int round = 0; round < ncols-1; round++) {
                int round_rotated = 0;

                // Distribute columns pairs (p, q) among threads dynamically
                #pragma omp for schedule(dynamic, 8)
                for (int k = 0; k < ncols/2; k++) {

                    // Initialize p and q with the column to take into account
                    int p = player_idx[k];
                    int q = player_idx[ncols - 1 - k];
                    if (p > q) {int temp = p; p = q; q = temp;} // ensure order

                    // Compute the dot products
                    float a_pp = dot_product(U, nrows, p, p);
                    float a_qq = dot_product(U, nrows, q, q);
                    float a_pq = dot_product(U, nrows, p, q);

                    // Compute the orthogonality criterion
                    float a_pq2 = a_pq * a_pq;
                    float limit = TOL2 * (a_pp * a_qq);

                    // Rotate if columns are not orthogonal
                    if (a_pq2 >= limit) {

                        // Compute rotation parameters
                        float tau = (a_qq - a_pp)/(2.0f*a_pq);
                        float t, t1, t2;
                        t1 = -tau + sqrtf(1.0f + tau*tau);
                        t2 = -tau - sqrtf(1.0f + tau*tau); 
                        
                        if (fabsf(t1) < fabsf(t2)) t = t1; else t = t2;

                        float c = 1.0f / sqrtf(1.0f + t*t);
                        float s = c * t;

                        // Rotate columns of U and Vt
                        J(U, nrows, p, q, c, s);
                        J(Vt, ncols, p, q, c, s);

                        round_rotated = 1; // Rotation occurred in the thread
                    }
                } 

                // Update rotation flag
                if (round_rotated > 0) {
                    #pragma omp atomic write // If a thread rotate has to communicate it globally
                    has_rotated = 1;
                }

                #pragma omp single // Global barrier, no thread can continue until all the current work is finished
                {
                    int temp = player_idx[1];
                    for (int i = 1; i < ncols - 1; i++) {
                        player_idx[i] = player_idx[i+1];
                    }
                    player_idx[ncols - 1] = temp;
                }
            }


            // Check the convergence in the current sweep
            #pragma omp single
            {
                if (has_rotated == 0) {
                    // Convergence
                    converged=1; // Exit condition
                } else {
                    sweep++;
                }
            }
            
            // Break if converged
            if (sweep > MAX_SWEEPS) break;
        } 
    } 

    free(player_idx);

    // Extract singular values
    for (int j=0; j<ncols; j++) {
        S[j] = sqrtf(dot_product(U, nrows, j, j));
    }

    // Normalization
    for (int j=0; j<ncols; j++) {
        if (S[j] > TOL) {
            float inv = 1.0f / S[j];
            for (int i=0; i<nrows; i++) {
                U[j*nrows + i] *= inv;
            }
        }
    }
    
    return sweep;
}

int main(int argc, char *argv[]) {

    // Set the number of threads to use depending on what we want to test
    // int num_threads = omp_get_max_threads(); // Use for manual testing
    int num_threads = 4; // best scenario for MacBook Air M2
    // int num_threads = 1; // Use for python-authomatized script
    if (argc > 1) {
        num_threads = atoi(argv[1]);
    }
    omp_set_num_threads(num_threads);
    
    // Generate dynamic filenames
    char filename_dataset[64];
    char filename_svd[64];
    char filename_time[64];
    char filename_errors[64];

    // Create files
    sprintf(filename_dataset, "datasets/dataset_%d.dat", N_ROWS);
    sprintf(filename_svd, "svd_data/svd_jacobi_omp_%d.dat", N_ROWS);
    sprintf(filename_time, "time_data/tsvd_jacobi_omp_%d.dat", N_ROWS);
    sprintf(filename_errors, "errors_data/errors_jacobi_omp_%d.dat", N_ROWS);

    // Open dataset file
    FILE *ifile = fopen(filename_dataset, "rb");
    if (!ifile) {
        ifile = fopen("dataset.dat", "rb");
        if (!ifile) {
            perror("Error opening dataset file");
            return EXIT_FAILURE;
        }
    }

    // Save the singular values
    FILE *sfile = fopen(filename_svd, "wb");
    if (!sfile) { perror("Error opening svd file"); return EXIT_FAILURE; }

    // Save the times
    FILE *tfile = fopen(filename_time, "wb");
    if (!tfile) { perror("Error opening time file"); return EXIT_FAILURE; }

    // Save the reconstruction errors
    FILE *efile = fopen(filename_errors, "wb");
    if (!efile) { perror("Error opening errors file"); return EXIT_FAILURE; }

    // Allocate matrices
    float *A, *U, *Vt, *SIGMA;
    double *times, *errors;
    
    posix_memalign((void**)&A, 64, N_ROWS*N_COLS * sizeof(float));
    posix_memalign((void**)&U, 64, N_ROWS*N_COLS * sizeof(float));
    posix_memalign((void**)&Vt, 64, N_COLS*N_COLS * sizeof(float));
    posix_memalign((void**)&SIGMA, 64, N_COLS * sizeof(float));
    
    // Allocate vectors
    times = (double*)malloc(N_MATRICES * sizeof(double)); 
    double total_time = 0.0;
    errors = (double*)malloc(N_MATRICES * sizeof(double));

    // Allocation for reconstruction buffer
    float *A_reconstructed = (float*)malloc(N_ROWS*N_COLS * sizeof(float));

    if (!A || !U || !Vt || !SIGMA || !times || !errors || !A_reconstructed) {
        perror("Error malloc");
        return EXIT_FAILURE;
    }

    // Loop over the matrices in the dataset
    printf("\nReading dataset...\n");
    for (int n=0; n<N_MATRICES; n++) {
        
        size_t read_count = fread(A, sizeof(float), N_ROWS*N_COLS, ifile);

        if (read_count != N_ROWS*N_COLS) {
            fprintf(stderr, "Error reading matrix %d: elements read %zu, expected %d\n", 
                    n+1, read_count, N_ROWS * N_COLS);
            break; 
        }

        printf("Matrix %d/%d loaded correctly in memory.\n", n+1, N_MATRICES);

        // Jacobi algorithm
        double start = omp_get_wtime();
        int sweeps = jacobi(A, Vt, SIGMA, U, N_ROWS, N_COLS);
        double stop = omp_get_wtime();

        // Compute elapsed time and store
        double elapsed = stop - start;
        times[n] = elapsed;
        total_time += elapsed;

        // Calculate reconstruction errors        
        double reconstruction_error = 0.0;

        // Compute the reconstruction error
        # pragma omp parallel for reduction(+:reconstruction_error)
        for (int j = 0; j < N_COLS; j++) {
            for (int i = 0; i < N_ROWS; i++) {
                double sum = 0.0; 
                for (int k = 0; k < N_COLS; k++) {
                    sum += (double)U[k*N_ROWS + i] * (double)SIGMA[k] * (double)Vt[k*N_COLS + j];
                }
            
                double diff = (double)A[j*N_ROWS + i] - sum;
                reconstruction_error += diff*diff;
            }
        }
        errors[n] = sqrt(reconstruction_error); // save errors

        // Write singular values on file
        fwrite(SIGMA, sizeof(float), N_COLS, sfile);
        
        printf("Matrix %d/%d Singular Values: [ ", n+1, N_MATRICES);
        for (int i = 0; i < 5; i++)
            printf("%.4f ", SIGMA[i]);
    
        printf("...]\n");
        printf("SVD computed in %.4f seconds (Sweeps: %d).\n", elapsed, sweeps);
        printf("Reconstruction (Frobenius) error: %e\n\n", errors[n]);
    }

    // Save times and errors to file
    fwrite(times, sizeof(double), N_MATRICES, tfile);
    fwrite(errors, sizeof(double), N_MATRICES, efile);

    printf("Processing completed.\n");
    printf("Total SVD time: %.4f s\n", total_time);
    printf("Average time: %.4f s\n", total_time/N_MATRICES);

    // Cleanup
    free(A), free(U), free(Vt), free(SIGMA), free(times), free(errors), free(A_reconstructed);
    
    fclose(ifile), fclose(sfile), fclose(tfile), fclose(efile);

    return 0;
}