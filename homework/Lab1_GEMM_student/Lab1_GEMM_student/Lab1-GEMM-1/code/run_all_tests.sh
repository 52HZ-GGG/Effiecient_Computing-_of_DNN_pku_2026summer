#!/bin/bash

echo "===== Lab1 GEMM Optimization Experiments ====="
echo ""

cd "$(dirname "$0")"

# Compile Q1 & Q3 - Optimized matrix multiplication
echo "Compiling Q1 & Q3 - Optimized Matrix Multiplication..."
g++ matmul_optimized.cpp -o matmul_optimized -std=c++17 -O3 -Wall

if [ $? -eq 0 ]; then
    echo "✓ Compilation successful!"
    echo ""
    echo "Running Q1 & Q3 tests..."
    ./matmul_optimized > results_q1_q3.txt 2>&1
    echo "Results saved to results_q1_q3.txt"
    echo ""
else
    echo "✗ Compilation failed for matmul_optimized.cpp"
    exit 1
fi

# Compile Q2 - im2col Convolution
echo "Compiling Q2 - im2col Convolution..."
g++ im2col.cpp -o im2col -std=c++17 -O3 -Wall

if [ $? -eq 0 ]; then
    echo "✓ Compilation successful!"
    echo ""
    echo "Running Q2 tests..."
    ./im2col > results_q2.txt 2>&1
    echo "Results saved to results_q2.txt"
    echo ""
else
    echo "✗ Compilation failed for im2col.cpp"
    exit 1
fi

echo "===== All tests completed ====="
echo "Results:"
echo "  Q1 & Q3: results_q1_q3.txt"
echo "  Q2:      results_q2.txt"
