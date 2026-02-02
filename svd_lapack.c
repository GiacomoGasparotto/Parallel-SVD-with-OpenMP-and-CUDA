/**
 * @file svd_lapack.c
 * @author Giacomo Gasparotto (2156362)
 * @course Modern Computing for Physics
 *
 * @brief Baseline implementation of SVD using the LAPACK library.
 *
 * This program serves two main purposes in the project context:
 * 
 * 1. Data Generation: Creates a synthetic dataset of random matrices
 * sampled from a uniform distribution U(-1, 1). This ensures that the other implementations
 * (OpenMP, CUDA) run on the exact same data.
 * 
 * 2. Performance and Accuracy baseline: Computes the SVD using the highly optimized
 * LAPACK routine "sgesvd".
 * The results (Singular values and Reconstruction errors) are saved and used
 * as the "Ground truth" to validate the accuracy of the parallel One-Sided Jacobi implementations.
 *
 * @benchmark Outputs:
 * - Singular values (.dat)
 * - Execution times (.dat)
 * - Frobenius reconstruction errors (.dat)
 */

// Include libraries
# include <stdio.h>
# include <stdlib.h>
# include <math.h>
# include <time.h>
# include <lapacke.h>

// Matrices parameters
# define N_ROWS 1024
# define N_COLS 512
# define N_MATRICES 5

// Dataset parameter
# define SEED 123

// Random number generators
// return a number in U[-1, 1]
static inline float generate_uniform() {
    return 2.0f*((float)rand()/(float)RAND_MAX) - 1.0f;
}

// Generate matrices
void generate_dataset(const char *filename){

    // Set seed
    srand(SEED);

    // Open an output file to write data
    FILE *ofile = fopen(filename, "wb"); 
    if (!ofile) {
        perror("fopen generation");
        exit(EXIT_FAILURE);
    }

    // Create and allocate memory for matrix object
    float *matrix = (float*)malloc((size_t)N_ROWS * N_COLS * sizeof(float));
    if (!matrix) {
        perror("malloc");
        fclose(ofile);
        exit(EXIT_FAILURE);
    }

    // Fill matrix in column-major order
    printf("\nGenerating dataset of %d matrices (%d, %d)...\n", N_MATRICES, N_ROWS, N_COLS);
    for (int n = 0; n < N_MATRICES; n++) {
        for (int j = 0; j < N_COLS; j++) {
            for (int i = 0; i < N_ROWS; i++) {
                matrix[j*N_ROWS + i] = generate_uniform();
            }
        }
        fwrite(matrix, sizeof(float), N_ROWS*N_COLS, ofile);
    }
    printf("Generation done -> %s\n", filename);

    // Free memory
    free(matrix);
    // Close file
    fclose(ofile);
    
    return;
}

int main() {

    // Generate dynamic filenames
    char filename_dataset[64];
    char filename_svd[64];
    char filename_time[64];
    char filename_errors[64];

    // Create files
    sprintf(filename_dataset, "datasets/dataset_%d.dat", N_ROWS);
    sprintf(filename_svd, "svd_data/svd_lapack_%d.dat", N_ROWS);
    sprintf(filename_time, "time_data/tsvd_lapack_%d.dat", N_ROWS);
    sprintf(filename_errors, "errors_data/errors_lapack_%d.dat", N_ROWS);

    // Compute the time to generate the dataset 
    clock_t dataset_start = clock();
    generate_dataset(filename_dataset); 
    clock_t dataset_stop = clock();
    double dataset_elapsed = (double)(dataset_stop - dataset_start) / CLOCKS_PER_SEC;
    
    printf("Dataset generated in %f seconds.\n\n", dataset_elapsed);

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
    if (!sfile) {perror("Error creating svd file"); return EXIT_FAILURE;}

    // Save the times
    FILE *tfile = fopen(filename_time, "wb");
    if (!tfile) {perror("Error creating time file"); return EXIT_FAILURE;}

    // Save the reconstruction errors
    FILE *efile = fopen(filename_errors, "wb");
    if (!efile) {perror("Error creating errors file"); return EXIT_FAILURE;}

    // Allocate matrices to compute SVD
    float *A        = (float*)malloc(N_ROWS*N_COLS * sizeof(float));
    float *A_backup = (float*)malloc(N_ROWS*N_COLS * sizeof(float)); 
    float *U        = (float*)malloc(N_ROWS*N_ROWS * sizeof(float)); 
    float *Vt       = (float*)malloc(N_COLS*N_COLS * sizeof(float));
    float *SIGMA    = (float*)malloc(N_COLS* sizeof(float));
    float *superb   = (float*)malloc((N_COLS-1) * sizeof(float)); 

    // SVD time vector
    float *svd_times  = (float*)malloc(N_MATRICES * sizeof(float));
    double tot_svd_time = 0.0;
    // SVD error vector
    double *svd_errors = (double*)malloc(N_MATRICES * sizeof(double)); 
    
    if (!A || !A_backup || !U || !Vt || !SIGMA || !superb || !svd_times || !svd_errors) {
        perror("Error malloc");
        return EXIT_FAILURE;
    }

    // Loop over the matrices in the dataset
    printf("\nReading dataset...\n");
    for (int n=0; n<N_MATRICES; n++) {

        size_t read_count = fread(A, sizeof(float), N_ROWS*N_COLS, ifile);
        if (read_count != N_ROWS*N_COLS) {
            fprintf(stderr, "Error reading matrix %d\n", n + 1);
            break;
        }

        // Copy A to A_backup
        for(int i=0; i<N_ROWS*N_COLS; i++) A_backup[i] = A[i];

        // === Compute SVD ===
        clock_t svd_start = clock(); // Start the timer

        // A = U*SIGMA*Vt 
        lapack_int info = LAPACKE_sgesvd( 
            LAPACK_COL_MAJOR,   
            'A', 'A',           
            N_ROWS, N_COLS,     
            A, N_ROWS,          
            SIGMA,              
            U, N_ROWS,          
            Vt, N_COLS,         
            superb              
        );

        clock_t svd_stop = clock(); // Stop the timer

        // Compute elapsed time and store
        float svd_elapsed = (float)(svd_stop - svd_start)/CLOCKS_PER_SEC;
        svd_times[n] = svd_elapsed;
        tot_svd_time += svd_elapsed;

        // Compute reconstruction error
        double reconstruction_error = 0.0;
        
        for (int j = 0; j < N_COLS; j++) {
            for (int i = 0; i < N_ROWS; i++) {
                double reconstructed_val = 0.0; 
                for (int k = 0; k < N_COLS; k++) {
                    double u = (double)U[k * N_ROWS + i];
                    double s = (double)SIGMA[k];
                    double vt = (double)Vt[j * N_COLS + k]; 
                    
                    reconstructed_val += u * s * vt;
                }
                
                double original = (double)A_backup[j*N_ROWS + i]; 
                double diff = original - reconstructed_val; 
                reconstruction_error += diff*diff;
            }
        }
        svd_errors[n] = sqrt(reconstruction_error); // save errors

        // LAPACK check for convergence
        if (info>0)
            printf("Matrix %d: SVD failed to converge.\n", n+1);

        else if (info < 0) 
            printf("Matrix %d: Illegal value in parameter %d.\n", n+1, -info);
         
        else {
            // Write singular values on file
            fwrite(SIGMA, sizeof(float), N_COLS, sfile);

            printf("Matrix %d/%d Singular Values: [ ", n+1, N_MATRICES);
            for (int i = 0; i < 5; i++) 
                printf("%.4f ", SIGMA[i]);
        

            printf("... ]\n");
            printf("SVD computed in %f seconds.\n", svd_elapsed);
            printf("Reconstruction (Frobenius) error: %e\n\n", svd_errors[n]);
        }
    }
    
    // Save times and errors to files
    fwrite(svd_times, sizeof(float), N_MATRICES, tfile);
    fwrite(svd_errors, sizeof(double), N_MATRICES, efile); 

    printf("Processing completed.\n");
    printf("Total SVD time: %.6f seconds\n", tot_svd_time);
    printf("Average time per matrix: %.6f seconds\n\n", tot_svd_time/N_MATRICES);
    
    // Cleanup
    free(A), free(A_backup), free(U), free(Vt), free(SIGMA), free(superb), free(svd_times), free(svd_errors);

    fclose(ifile), fclose(sfile), fclose(tfile), fclose(efile);
    
    return 0;
}