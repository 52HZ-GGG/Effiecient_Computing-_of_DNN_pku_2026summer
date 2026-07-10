// Q2: im2col Implementation for Convolution Optimization
// Compile: g++ Q2_im2col.cpp -o q2_im2col -std=c++17 -O3 -Wall && ./q2_im2col

#include <sys/time.h>
#include <iostream>
#include <cstring>
#include <cassert>
 #include <ctime>
 #include <vector>
#include <cmath>
#include <iomanip>

double get_time() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec + 1e-6 * tv.tv_usec;
}

// Problem configuration
const int batch = 1;
const int in_channels = 3;
const int height = 56;
const int width = 56;
const int out_channels = 64;
const int kernel_size = 3;
const int stride = 1;
const int padding = 0;

const int output_height = (height + 2 * padding - kernel_size) / stride + 1;  // 54
const int output_width = (width + 2 * padding - kernel_size) / stride + 1;    // 54
const int col_height = kernel_size * kernel_size * in_channels;  // 27
const int col_width = output_height * output_width;              // 2916

// Global matrices
float input[in_channels][height][width];
float kernel[out_channels][in_channels][kernel_size][kernel_size];
float output[out_channels][output_height][output_width];
float col_matrix[col_height][col_width];
float kernel_matrix[out_channels][col_height];

 void init_random() {
   srand(time(0));
   // Initialize input with random values
   for (int c = 0; c < in_channels; c++) {
    for (int h = 0; h < height; h++) {
      for (int w = 0; w < width; w++) {
        input[c][h][w] = (float)rand() / RAND_MAX;
      }
    }
  }

  // Initialize kernel with random values
  for (int oc = 0; oc < out_channels; oc++) {
    for (int ic = 0; ic < in_channels; ic++) {
      for (int kh = 0; kh < kernel_size; kh++) {
        for (int kw = 0; kw < kernel_size; kw++) {
          kernel[oc][ic][kh][kw] = (float)rand() / RAND_MAX;
        }
      }
    }
  }
}

// Standard convolution (naive reference implementation)
void convolution_naive() {
  memset(output, 0, sizeof(output));

  for (int oc = 0; oc < out_channels; oc++) {
    for (int oh = 0; oh < output_height; oh++) {
      for (int ow = 0; ow < output_width; ow++) {
        float sum = 0.0f;
        for (int ic = 0; ic < in_channels; ic++) {
          for (int kh = 0; kh < kernel_size; kh++) {
            for (int kw = 0; kw < kernel_size; kw++) {
              int ih = oh * stride + kh - padding;
              int iw = ow * stride + kw - padding;

              if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
                sum += input[ic][ih][iw] * kernel[oc][ic][kh][kw];
              }
            }
          }
        }
        output[oc][oh][ow] = sum;
      }
    }
  }
}

// im2col transformation: convert input image patches to column matrix
void im2col_transform() {
  memset(col_matrix, 0, sizeof(col_matrix));

  int col_idx = 0;
  for (int oh = 0; oh < output_height; oh++) {
    for (int ow = 0; ow < output_width; ow++) {
      int patch_idx = 0;
      for (int ic = 0; ic < in_channels; ic++) {
        for (int kh = 0; kh < kernel_size; kh++) {
          for (int kw = 0; kw < kernel_size; kw++) {
            int ih = oh * stride + kh - padding;
            int iw = ow * stride + kw - padding;

            if (ih >= 0 && ih < height && iw >= 0 && iw < width) {
              col_matrix[patch_idx][col_idx] = input[ic][ih][iw];
            } else {
              col_matrix[patch_idx][col_idx] = 0.0f;
            }
            patch_idx++;
          }
        }
      }
      col_idx++;
    }
  }
}

// Reshape kernel to matrix form [out_channels x col_height]
void reshape_kernel() {
  memset(kernel_matrix, 0, sizeof(kernel_matrix));

  for (int oc = 0; oc < out_channels; oc++) {
    for (int ic = 0; ic < in_channels; ic++) {
      for (int kh = 0; kh < kernel_size; kh++) {
        for (int kw = 0; kw < kernel_size; kw++) {
          int matrix_idx = ic * kernel_size * kernel_size + kh * kernel_size + kw;
          kernel_matrix[oc][matrix_idx] = kernel[oc][ic][kh][kw];
        }
      }
    }
  }
}

// GEMM-based convolution using im2col
void convolution_im2col() {
  memset(output, 0, sizeof(output));

  // Transform input to column matrix
  im2col_transform();

  // Reshape kernel to matrix form
  reshape_kernel();

  // GEMM: output = kernel_matrix @ col_matrix
  // Dimensions: [out_channels x col_height] @ [col_height x col_width]
  //           = [out_channels x col_width]
  for (int oc = 0; oc < out_channels; oc++) {
    for (int col = 0; col < col_width; col++) {
      float sum = 0.0f;
      for (int k = 0; k < col_height; k++) {
        sum += kernel_matrix[oc][k] * col_matrix[k][col];
      }
      int oh = col / output_width;
      int ow = col % output_width;
      output[oc][oh][ow] = sum;
    }
  }
}

// Verify correctness by comparing naive and im2col results
 bool verify_correctness() {
   std::vector<float> output_naive(out_channels * output_height * output_width);
   memcpy(output_naive.data(), &output[0][0][0], output_naive.size() * sizeof(float));
   convolution_naive();

  bool correct = true;
  const float epsilon = 1e-4;
  for (int oc = 0; oc < out_channels; oc++) {
    for (int oh = 0; oh < output_height; oh++) {
      for (int ow = 0; ow < output_width; ow++) {
         float diff = std::abs(output[oc][oh][ow] - output_naive[oc * output_height * output_width + oh * output_width + ow]);
        if (diff > epsilon) {
          correct = false;
          std::cout << "Mismatch at [" << oc << "][" << oh << "][" << ow << "]: "
                    << output[oc][oh][ow] << " vs " << output_naive[oc * output_height * output_width + oh * output_width + ow] << std::endl;
           return false;
         }
      }
    }
  }
  return correct;
}

int main() {
  std::cout << "========================================" << std::endl;
  std::cout << "Q2: im2col Convolution Implementation" << std::endl;
  std::cout << "========================================\n" << std::endl;

  std::cout << "Configuration:" << std::endl;
  std::cout << "  Input shape:    [" << batch << ", " << in_channels << ", " << height << ", " << width << "]" << std::endl;
  std::cout << "  Kernel shape:   [" << out_channels << ", " << in_channels << ", " << kernel_size << ", " << kernel_size << "]" << std::endl;
  std::cout << "  Output shape:   [" << batch << ", " << out_channels << ", " << output_height << ", " << output_width << "]" << std::endl;
  std::cout << "  im2col matrix:  [" << col_height << ", " << col_width << "]" << std::endl;
  std::cout << "  Kernel matrix:  [" << out_channels << ", " << col_height << "]" << std::endl << std::endl;

  init_random();

  // Test naive convolution
  std::cout << "Testing Naive Convolution..." << std::endl;
  double t1 = get_time();
  convolution_naive();
  double naive_time = get_time() - t1;
  std::cout << "  Time: " << std::fixed << std::setprecision(6) << naive_time * 1000 << " ms" << std::endl;

  // Test im2col convolution
  std::cout << "\nTesting im2col Convolution..." << std::endl;
  double t2 = get_time();
  convolution_im2col();
  double im2col_time = get_time() - t2;
  std::cout << "  Time: " << std::fixed << std::setprecision(6) << im2col_time * 1000 << " ms" << std::endl;

  // Performance comparison
  std::cout << "\nPerformance Analysis:" << std::endl;
  std::cout << "  Speedup: " << std::fixed << std::setprecision(2) << naive_time / im2col_time << "x" << std::endl;
  std::cout << "  Improvement: " << (naive_time - im2col_time) / naive_time * 100 << "%" << std::endl;

  // Verify correctness
  std::cout << "\nVerification:" << std::endl;
  if (verify_correctness()) {
    std::cout << "  ✓ Results are correct!" << std::endl;
  } else {
    std::cout << "  ✗ Results mismatch!" << std::endl;
  }

  std::cout << "\n========================================" << std::endl;
  std::cout << "Key Benefits of im2col:" << std::endl;
  std::cout << "  1. Converts irregular convolution to regular GEMM" << std::endl;
  std::cout << "  2. Enables use of highly optimized BLAS libraries" << std::endl;
  std::cout << "  3. Facilitates SIMD vectorization" << std::endl;
  std::cout << "  4. GPU acceleration friendly (cuBLAS)" << std::endl;
  std::cout << "========================================\n" << std::endl;

  return 0;
}
