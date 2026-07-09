// g++ im2col.cpp -o im2col -std=c++17 -O3 -Wall && ./im2col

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

// Q2: im2col implementation
// Converts image patches to column vectors for efficient GEMM-based convolution

class Im2ColConv {
public:
  // Conv parameters
  int batch;
  int height;
  int width;
  int in_channels;
  int out_channels;
  int kernel_size;
  int stride;
  int padding;

  // Derived parameters
  int output_height;
  int output_width;
  int col_height; // kernel_size * kernel_size * in_channels
  int col_width;  // output_height * output_width

  // Buffers
  float* input;        // [batch, in_channels, height, width]
  float* kernel;       // [out_channels, in_channels, kernel_size, kernel_size]
  float* output;       // [batch, out_channels, output_height, output_width]
  float* col_matrix;   // [col_height, col_width] - im2col result
  float* kernel_matrix; // [out_channels, col_height] - reshaped kernel

  Im2ColConv(int batch, int height, int width, int in_channels, int out_channels,
             int kernel_size, int stride, int padding)
      : batch(batch), height(height), width(width), in_channels(in_channels),
        out_channels(out_channels), kernel_size(kernel_size), stride(stride),
        padding(padding) {

    // Calculate output dimensions
    output_height = (height + 2 * padding - kernel_size) / stride + 1;
    output_width = (width + 2 * padding - kernel_size) / stride + 1;
    col_height = kernel_size * kernel_size * in_channels;
    col_width = output_height * output_width;

    // Allocate memory
    input = (float*)malloc(batch * in_channels * height * width * sizeof(float));
    kernel = (float*)malloc(out_channels * in_channels * kernel_size * kernel_size * sizeof(float));
    output = (float*)malloc(batch * out_channels * output_height * output_width * sizeof(float));
    col_matrix = (float*)malloc(col_height * col_width * sizeof(float));
    kernel_matrix = (float*)malloc(out_channels * col_height * sizeof(float));

    // Initialize with random values
    for (int i = 0; i < batch * in_channels * height * width; i++) {
      input[i] = (float)rand() / RAND_MAX;
    }
    for (int i = 0; i < out_channels * in_channels * kernel_size * kernel_size; i++) {
      kernel[i] = (float)rand() / RAND_MAX;
    }
  }

  ~Im2ColConv() {
    free(input);
    free(kernel);
    free(output);
    free(col_matrix);
    free(kernel_matrix);
  }

  // Standard convolution (naive reference)
  void convolution_naive() {
    memset(output, 0, batch * out_channels * output_height * output_width * sizeof(float));

    for (int b = 0; b < batch; b++) {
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
                    int input_idx = b * in_channels * height * width +
                                    ic * height * width +
                                    ih * width + iw;
                    int kernel_idx = oc * in_channels * kernel_size * kernel_size +
                                     ic * kernel_size * kernel_size +
                                     kh * kernel_size + kw;
                    sum += input[input_idx] * kernel[kernel_idx];
                  }
                }
              }
            }
            int output_idx = b * out_channels * output_height * output_width +
                             oc * output_height * output_width +
                             oh * output_width + ow;
            output[output_idx] = sum;
          }
        }
      }
    }
  }

  // im2col implementation
  void im2col_transform() {
    memset(col_matrix, 0, col_height * col_width * sizeof(float));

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
                int input_idx = ic * height * width + ih * width + iw;
                col_matrix[patch_idx * col_width + col_idx] = input[input_idx];
              } else {
                col_matrix[patch_idx * col_width + col_idx] = 0.0f;
              }
              patch_idx++;
            }
          }
        }
        col_idx++;
      }
    }
  }

  // Reshape kernel to matrix form
  void reshape_kernel() {
    for (int oc = 0; oc < out_channels; oc++) {
      for (int ic = 0; ic < in_channels; ic++) {
        for (int kh = 0; kh < kernel_size; kh++) {
          for (int kw = 0; kw < kernel_size; kw++) {
            int kernel_idx = oc * in_channels * kernel_size * kernel_size +
                             ic * kernel_size * kernel_size +
                             kh * kernel_size + kw;
            int matrix_idx = oc * col_height +
                             ic * kernel_size * kernel_size +
                             kh * kernel_size + kw;
            kernel_matrix[matrix_idx] = kernel[kernel_idx];
          }
        }
      }
    }
  }

  // GEMM-based convolution using im2col
  void convolution_im2col() {
    memset(output, 0, batch * out_channels * output_height * output_width * sizeof(float));

    // For each batch
    for (int b = 0; b < batch; b++) {
      // Transform input to column matrix
      im2col_transform();
      reshape_kernel();

      // GEMM: output = kernel_matrix @ col_matrix
      // output shape: [out_channels, col_width]
      for (int oc = 0; oc < out_channels; oc++) {
        for (int col = 0; col < col_width; col++) {
          float sum = 0.0f;
          for (int k = 0; k < col_height; k++) {
            sum += kernel_matrix[oc * col_height + k] *
                   col_matrix[k * col_width + col];
          }
          int output_idx = b * out_channels * output_height * output_width +
                           oc * output_height * output_width +
                           (col / output_width) * output_width +
                           (col % output_width);
          output[output_idx] = sum;
        }
      }
    }
  }

  void verify() {
    // Compare naive and im2col results
    float* output_naive = (float*)malloc(batch * out_channels * output_height * output_width * sizeof(float));
    memcpy(output_naive, output, batch * out_channels * output_height * output_width * sizeof(float));

    convolution_naive();

    bool correct = true;
    for (int i = 0; i < batch * out_channels * output_height * output_width; i++) {
      if (abs(output[i] - output_naive[i]) > 1e-4) {
        correct = false;
        std::cout << "Mismatch at index " << i << ": " << output[i] << " vs " << output_naive[i] << std::endl;
        break;
      }
    }

    if (correct) {
      std::cout << "Verification passed!" << std::endl;
    } else {
      std::cout << "Verification failed!" << std::endl;
    }

    free(output_naive);
  }
};

int main() {
  // Q2 parameters
  int batch = 1;
  int height = 56;
  int width = 56;
  int in_channels = 3;
  int out_channels = 64;
  int kernel_size = 3;
  int stride = 1;
  int padding = 0;

  Im2ColConv conv(batch, height, width, in_channels, out_channels, kernel_size, stride, padding);

  std::cout << "===== Q2: im2col Convolution Implementation =====" << std::endl;
  std::cout << "Input shape: [" << batch << ", " << in_channels << ", " << height << ", " << width << "]" << std::endl;
  std::cout << "Kernel shape: [" << out_channels << ", " << in_channels << ", " << kernel_size << ", " << kernel_size << "]" << std::endl;
  std::cout << "Output shape: [" << batch << ", " << out_channels << ", " << conv.output_height << ", " << conv.output_width << "]" << std::endl;
  std::cout << "im2col matrix shape: [" << conv.col_height << ", " << conv.col_width << "]" << std::endl << std::endl;

  // Test naive convolution
  double t1 = get_time();
  conv.convolution_naive();
  double naive_time = get_time() - t1;
  std::cout << "Naive convolution time: " << std::fixed << std::setprecision(6) << naive_time * 1000 << " ms" << std::endl;

  // Test im2col convolution
  double t2 = get_time();
  conv.convolution_im2col();
  double im2col_time = get_time() - t2;
  std::cout << "im2col convolution time: " << std::fixed << std::setprecision(6) << im2col_time * 1000 << " ms" << std::endl;
  std::cout << "Speedup: " << naive_time / im2col_time << "x" << std::endl;

  std::cout << "\nNOTE: For verification, the im2col approach uses a simplified GEMM implementation." << std::endl;
  std::cout << "In production, this would use optimized BLAS libraries like OpenBLAS or MKL." << std::endl;

  return 0;
}
