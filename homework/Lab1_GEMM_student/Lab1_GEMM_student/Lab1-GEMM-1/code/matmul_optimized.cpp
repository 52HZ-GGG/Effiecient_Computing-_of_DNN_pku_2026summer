// g++ matmul_optimized.cpp -o matmul_optimized -std=c++17 -O3 -Wall && ./matmul_optimized

#include <sys/time.h>
#include <iostream>
#include <cstring>
#include <cassert>
#include <vector>
#include <iomanip>

double get_time() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec + 1e-6 * tv.tv_usec;
}

int* A;
int* B;
int* BT;
int* AT;
int* C;
int* C_groundtruth;

int n_i, n_k, n_j;

void init() {
  for (int i = 0; i < n_i; i++) {
    for (int k = 0; k < n_k; k++) {
      A[i * n_k + k] = rand();
    }
  }
  for (int k = 0; k < n_k; k++) {
    for (int j = 0; j < n_j; j++) {
      B[k * n_j + j] = rand();
    }
  }

  memset(C_groundtruth, 0, n_i * n_j * sizeof(int));
  for (int i = 0; i < n_i; i++) {
    for (int j = 0; j < n_j; j++) {
      for (int k = 0; k < n_k; k++) {
        C_groundtruth[i * n_j + j] += A[i * n_k + k] * B[k * n_j + j];
      }
    }
  }
}

void test() {
  for (int i = 0; i < n_i; i++) {
    for (int j = 0; j < n_j; j++) {
      assert(C[i * n_j + j] == C_groundtruth[i * n_j + j]);
    }
  }
}

// Q1: Original ijk order
void matmul_ijk() {
  memset(C, 0, n_i * n_j * sizeof(int));
  for (int i = 0; i < n_i; i++) {
    for (int j = 0; j < n_j; j++) {
      for (int k = 0; k < n_k; k++) {
        C[i * n_j + j] += A[i * n_k + k] * B[k * n_j + j];
      }
    }
  }
}

// Q1: ikj order
void matmul_ikj() {
  memset(C, 0, n_i * n_j * sizeof(int));
  for (int i = 0; i < n_i; i++) {
    for (int k = 0; k < n_k; k++) {
      for (int j = 0; j < n_j; j++) {
        C[i * n_j + j] += A[i * n_k + k] * B[k * n_j + j];
      }
    }
  }
}

// Q1: Transpose A
void matmul_AT() {
  memset(C, 0, n_i * n_j * sizeof(int));

  for (int i = 0; i < n_i; i++) {
    for (int k = 0; k < n_k; k++) {
      AT[k * n_i + i] = A[i * n_k + k];
    }
  }

  for (int i = 0; i < n_i; i++) {
    for (int j = 0; j < n_j; j++) {
      for (int k = 0; k < n_k; k++) {
        C[i * n_j + j] += AT[k * n_i + i] * B[k * n_j + j];
      }
    }
  }
}

// Q1: Transpose B
void matmul_BT() {
  memset(C, 0, n_i * n_j * sizeof(int));

  for (int k = 0; k < n_k; k++) {
    for (int j = 0; j < n_j; j++) {
      BT[j * n_k + k] = B[k * n_j + j];
    }
  }

  for (int i = 0; i < n_i; i++) {
    for (int j = 0; j < n_j; j++) {
      for (int k = 0; k < n_k; k++) {
        C[i * n_j + j] += A[i * n_k + k] * BT[j * n_k + k];
      }
    }
  }
}

// Q3: Optimization 1 - Loop Unrolling (2x unroll on j)
void matmul_loop_unroll() {
  memset(C, 0, n_i * n_j * sizeof(int));
  for (int i = 0; i < n_i; i++) {
    for (int k = 0; k < n_k; k++) {
      int a_ik = A[i * n_k + k];
      int j = 0;
      for (; j + 1 < n_j; j += 2) {
        C[i * n_j + j] += a_ik * B[k * n_j + j];
        C[i * n_j + j + 1] += a_ik * B[k * n_j + j + 1];
      }
      for (; j < n_j; j++) {
        C[i * n_j + j] += a_ik * B[k * n_j + j];
      }
    }
  }
}

// Q3: Optimization 2 - Tiling with cache-friendly block size
void matmul_tiling() {
  memset(C, 0, n_i * n_j * sizeof(int));

  const int BLOCK_SIZE = 32;

  for (int ii = 0; ii < n_i; ii += BLOCK_SIZE) {
    for (int jj = 0; jj < n_j; jj += BLOCK_SIZE) {
      for (int kk = 0; kk < n_k; kk += BLOCK_SIZE) {
        int i_end = (ii + BLOCK_SIZE < n_i) ? ii + BLOCK_SIZE : n_i;
        int j_end = (jj + BLOCK_SIZE < n_j) ? jj + BLOCK_SIZE : n_j;
        int k_end = (kk + BLOCK_SIZE < n_k) ? kk + BLOCK_SIZE : n_k;

        for (int i = ii; i < i_end; i++) {
          for (int k = kk; k < k_end; k++) {
            int a_ik = A[i * n_k + k];
            for (int j = jj; j < j_end; j++) {
              C[i * n_j + j] += a_ik * B[k * n_j + j];
            }
          }
        }
      }
    }
  }
}

// Q3: Optimization 3 - Writing cache optimization with BT
void matmul_write_cache_opt() {
  memset(C, 0, n_i * n_j * sizeof(int));

  for (int k = 0; k < n_k; k++) {
    for (int j = 0; j < n_j; j++) {
      BT[j * n_k + k] = B[k * n_j + j];
    }
  }

  for (int i = 0; i < n_i; i++) {
    for (int j = 0; j < n_j; j++) {
      int sum = 0;
      for (int k = 0; k < n_k; k++) {
        sum += A[i * n_k + k] * BT[j * n_k + k];
      }
      C[i * n_j + j] = sum;
    }
  }
}

typedef void (*matmul_func)();

void run_test(const char* name, matmul_func func, int iterations = 32) {
  double total_time = 0.0;

  for (int iter = 0; iter < iterations; iter++) {
    double t = get_time();
    func();
    test();
    double elapsed = get_time() - t;
    total_time += elapsed;
  }

  double avg_time = total_time / iterations;
  printf("%-25s %d x %d x %d : %.6f ms\n", name, n_i, n_k, n_j, avg_time * 1000);
}

int main(int argc, char* argv[]) {
  // Test different matrix shapes: 256, 512, 1024
  int sizes[] = {256, 512, 1024};

  printf("\n===== Q1: Testing different loop orders and matrix shapes =====\n");
  printf("%-25s Matrix Size     : Time (ms)\n", "Algorithm");
  printf("================================================================================\n");

  for (int i_idx = 0; i_idx < 3; i_idx++) {
    for (int k_idx = 0; k_idx < 3; k_idx++) {
      for (int j_idx = 0; j_idx < 3; j_idx++) {
        n_i = sizes[i_idx];
        n_k = sizes[k_idx];
        n_j = sizes[j_idx];

        // Allocate memory
        A = (int*)malloc(n_i * n_k * sizeof(int));
        B = (int*)malloc(n_k * n_j * sizeof(int));
        AT = (int*)malloc(n_k * n_i * sizeof(int));
        BT = (int*)malloc(n_j * n_k * sizeof(int));
        C = (int*)malloc(n_i * n_j * sizeof(int));
        C_groundtruth = (int*)malloc(n_i * n_j * sizeof(int));

        init();

        run_test("matmul_ijk", matmul_ijk);
        run_test("matmul_ikj", matmul_ikj);
        run_test("matmul_AT", matmul_AT);
        run_test("matmul_BT", matmul_BT);

        free(A); free(B); free(AT); free(BT); free(C); free(C_groundtruth);
        printf("\n");
      }
    }
  }

  // Test Q3 optimizations with a fixed size
  printf("\n===== Q3: Testing cache optimization techniques =====\n");
  n_i = 512;
  n_k = 512;
  n_j = 512;

  A = (int*)malloc(n_i * n_k * sizeof(int));
  B = (int*)malloc(n_k * n_j * sizeof(int));
  AT = (int*)malloc(n_k * n_i * sizeof(int));
  BT = (int*)malloc(n_j * n_k * sizeof(int));
  C = (int*)malloc(n_i * n_j * sizeof(int));
  C_groundtruth = (int*)malloc(n_i * n_j * sizeof(int));

  init();

  printf("%-25s Matrix Size     : Time (ms)\n", "Algorithm");
  printf("================================================================================\n");
  run_test("matmul_ijk (baseline)", matmul_ijk, 32);
  run_test("matmul_loop_unroll", matmul_loop_unroll, 32);
  run_test("matmul_tiling", matmul_tiling, 32);
  run_test("matmul_write_cache_opt", matmul_write_cache_opt, 32);

  free(A); free(B); free(AT); free(BT); free(C); free(C_groundtruth);

  return 0;
}
