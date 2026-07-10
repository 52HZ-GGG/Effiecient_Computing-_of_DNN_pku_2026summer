// CMSC5743 Lab 02 - Q1: Strassen Matrix Multiplication
// Template file: implement all functions marked with TODO.
//
// Compile: g++ strassen_impl.cpp -o strassen -std=c++17 -O3 -Wall
// Run:     ./strassen
//
// Requirements:
//   - Implement Strassen algorithm for matrix multiplication C = A * B
//   - A is I x K, B is K x J (I, K, J in {256, 512, 1024})
//   - Compare runtime with naive matmul() from Lab 01
//   - Report speedup for each matrix size

#include <iostream>
#include <cstring>
#include <cmath>
#include <cassert>
#include <sys/time.h>

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, nullptr);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

// ============================================================
//  Helper: allocate / free n x n float matrix
// ============================================================
float** alloc_matrix(int n) {
    float** M = new float*[n];
    for (int i = 0; i < n; i++) {
        M[i] = new float[n]();
    }
    return M;
}

void free_matrix(float** M, int n) {
    for (int i = 0; i < n; i++) delete[] M[i];
    delete[] M;
}

// ============================================================
//  TODO: Matrix addition  C = A + B  (n x n)
// ============================================================
void matrix_add(float** A, float** B, float** C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C[i][j] = A[i][j] + B[i][j];
}

// ============================================================
//  TODO: Matrix subtraction  C = A - B  (n x n)
// ============================================================
void matrix_sub(float** A, float** B, float** C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C[i][j] = A[i][j] - B[i][j];
}

// ============================================================
//  Helper: naive matrix multiply for float** (base case)
// ============================================================
static void naive_mul(float** A, float** B, float** C, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C[i][j] = 0.0f;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float aik = A[i][k];
            for (int j = 0; j < n; j++)
                C[i][j] += aik * B[k][j];
        }
}

// ============================================================
//  TODO: Strassen algorithm for n x n square matrices
//        C = A * B
//        n is guaranteed to be a power of 2.
//        Base case: when n <= threshold, fall back to naive multiply.
// ============================================================
void strassen(float** A, float** B, float** C, int n) {
    // Base case: use naive multiplication for small matrices
    if (n <= 64) {
        naive_mul(A, B, C, n);
        return;
    }

    int half = n / 2;

    // Allocate sub-matrices for A and B
    float** A11 = alloc_matrix(half);
    float** A12 = alloc_matrix(half);
    float** A21 = alloc_matrix(half);
    float** A22 = alloc_matrix(half);
    float** B11 = alloc_matrix(half);
    float** B12 = alloc_matrix(half);
    float** B21 = alloc_matrix(half);
    float** B22 = alloc_matrix(half);

    // Split A and B into 4 sub-matrices each
    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            A11[i][j] = A[i][j];
            A12[i][j] = A[i][j + half];
            A21[i][j] = A[i + half][j];
            A22[i][j] = A[i + half][j + half];
            B11[i][j] = B[i][j];
            B12[i][j] = B[i][j + half];
            B21[i][j] = B[i + half][j];
            B22[i][j] = B[i + half][j + half];
        }
    }

    // Allocate temporary matrices for the 7 products and intermediates
    float** T1 = alloc_matrix(half);
    float** T2 = alloc_matrix(half);
    float** M1 = alloc_matrix(half);
    float** M2 = alloc_matrix(half);
    float** M3 = alloc_matrix(half);
    float** M4 = alloc_matrix(half);
    float** M5 = alloc_matrix(half);
    float** M6 = alloc_matrix(half);
    float** M7 = alloc_matrix(half);

    // M1 = (A11 + A22) * (B11 + B22)
    matrix_add(A11, A22, T1, half);
    matrix_add(B11, B22, T2, half);
    strassen(T1, T2, M1, half);

    // M2 = (A21 + A22) * B11
    matrix_add(A21, A22, T1, half);
    strassen(T1, B11, M2, half);

    // M3 = A11 * (B12 - B22)
    matrix_sub(B12, B22, T1, half);
    strassen(A11, T1, M3, half);

    // M4 = A22 * (B21 - B11)
    matrix_sub(B21, B11, T1, half);
    strassen(A22, T1, M4, half);

    // M5 = (A11 + A12) * B22
    matrix_add(A11, A12, T1, half);
    strassen(T1, B22, M5, half);

    // M6 = (A21 - A11) * (B11 + B12)
    matrix_sub(A21, A11, T1, half);
    matrix_add(B11, B12, T2, half);
    strassen(T1, T2, M6, half);

    // M7 = (A12 - A22) * (B21 + B22)
    matrix_sub(A12, A22, T1, half);
    matrix_add(B21, B22, T2, half);
    strassen(T1, T2, M7, half);

    // Combine: C11, C12, C21, C22
    // C11 = M1 + M4 - M5 + M7
    // C12 = M3 + M5
    // C21 = M2 + M4
    // C22 = M1 - M2 + M3 + M6

    // Compute C11 = M1 + M4 - M5 + M7 via T1, T2
    matrix_add(M1, M4, T1, half);
    matrix_sub(T1, M5, T2, half);
    matrix_add(T2, M7, T1, half);   // T1 = C11

    // Compute C12 = M3 + M5  into T2
    matrix_add(M3, M5, T2, half);

    // Assemble C from its sub-matrices directly:
    // C11 in T1, C12 in T2; C21 and C22 computed on the fly
    for (int i = 0; i < half; i++) {
        for (int j = 0; j < half; j++) {
            C[i][j]               = T1[i][j];                // C11
            C[i][j + half]        = T2[i][j];                // C12
            C[i + half][j]        = M2[i][j] + M4[i][j];     // C21 = M2 + M4
            C[i + half][j + half] = M1[i][j] - M2[i][j] + M3[i][j] + M6[i][j]; // C22
        }
    }

    // Free all temporary matrices
    free_matrix(A11, half); free_matrix(A12, half);
    free_matrix(A21, half); free_matrix(A22, half);
    free_matrix(B11, half); free_matrix(B12, half);
    free_matrix(B21, half); free_matrix(B22, half);
    free_matrix(T1, half);  free_matrix(T2, half);
    free_matrix(M1, half);  free_matrix(M2, half);
    free_matrix(M3, half);  free_matrix(M4, half);
    free_matrix(M5, half);  free_matrix(M6, half);
    free_matrix(M7, half);
}

// ============================================================
//  TODO: Top-level Strassen multiply for non-square matrices
//        C (I x J) = A (I x K) * B (K x J)
//        Must handle non-power-of-2 dimensions by padding.
// ============================================================
void strassen_multiply(const float* A, int I, int K,
                       const float* B, int K2, int J,
                       float* C) {
    assert(K == K2);

    // 1. Find N = next power of 2 >= max(I, K, J)
    int max_dim = I;
    if (K > max_dim) max_dim = K;
    if (J > max_dim) max_dim = J;

    int N = 1;
    while (N < max_dim) N <<= 1;

    // 2. Create N x N padded matrices for A, B, C (zero-padded)
    float** pA = alloc_matrix(N);
    float** pB = alloc_matrix(N);
    float** pC = alloc_matrix(N);

    // Copy A into pA (top-left I x K)
    for (int i = 0; i < I; i++)
        for (int k = 0; k < K; k++)
            pA[i][k] = A[i * K + k];

    // Copy B into pB (top-left K x J)
    for (int k = 0; k < K; k++)
        for (int j = 0; j < J; j++)
            pB[k][j] = B[k * J + j];

    // 3. Call strassen() on the padded matrices
    strassen(pA, pB, pC, N);

    // 4. Extract the I x J result into C
    for (int i = 0; i < I; i++)
        for (int j = 0; j < J; j++)
            C[i * J + j] = pC[i][j];

    // 5. Free temporary matrices
    free_matrix(pA, N);
    free_matrix(pB, N);
    free_matrix(pC, N);
}

// ============================================================
//  Naive matmul for correctness verification
//  C (I x J) = A (I x K) * B (K x J)
//  A, B, C are stored in row-major order.
// ============================================================
void matmul_naive(const float* A, int I, int K,
                  const float* B, int K2, int J,
                  float* C) {
    assert(K == K2);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * J + j];
            }
            C[i * J + j] = sum;
        }
    }
}

// ============================================================
//  Verify Strassen result against naive matmul
// ============================================================
void verify(const float* C_strassen, const float* C_naive, int I, int J) {
    float max_rel_err = 0.0f;
    for (int i = 0; i < I * J; i++) {
        float err = std::fabs(C_strassen[i] - C_naive[i]);
        float denom = std::max(std::fabs(C_naive[i]), 1.0f);
        float rel = err / denom;
        if (rel > max_rel_err) max_rel_err = rel;
    }
    std::cout << "  Max relative error: " << max_rel_err;
    if (max_rel_err < 1e-3f)
        std::cout << "  [PASS]" << std::endl;
    else
        std::cout << "  [FAIL]" << std::endl;
}

// ============================================================
//  Benchmark
// ============================================================
int main() {
    const int sizes[] = {256, 512, 1024};
    const int num_runs = 5;

    srand(42);

    for (int s = 0; s < 3; s++) {
        int n = sizes[s];
        int I = n, K = n, J = n;

        float* A = new float[I * K];
        float* B = new float[K * J];
        float* C_naive = new float[I * J];
        float* C_strassen = new float[I * J];

        for (int i = 0; i < I * K; i++) A[i] = (float)(rand() % 100) / 10.0f;
        for (int i = 0; i < K * J; i++) B[i] = (float)(rand() % 100) / 10.0f;

        // Benchmark naive
        double t_naive = 0;
        for (int r = 0; r < num_runs; r++) {
            double t = get_time();
            matmul_naive(A, I, K, B, K, J, C_naive);
            t_naive += get_time() - t;
        }
        t_naive /= num_runs;

        // Benchmark Strassen
        double t_strassen = 0;
        for (int r = 0; r < num_runs; r++) {
            double t = get_time();
            strassen_multiply(A, I, K, B, K, J, C_strassen);
            t_strassen += get_time() - t;
        }
        t_strassen /= num_runs;

        std::cout << "Matrix size: " << n << " x " << n << std::endl;
        std::cout << "  Naive:    " << t_naive    << " s" << std::endl;
        std::cout << "  Strassen: " << t_strassen << " s" << std::endl;
        std::cout << "  Speedup:  " << t_naive / t_strassen << "x" << std::endl;
        verify(C_strassen, C_naive, I, J);
        std::cout << std::endl;

        delete[] A;
        delete[] B;
        delete[] C_naive;
        delete[] C_strassen;
    }

    return 0;
}
