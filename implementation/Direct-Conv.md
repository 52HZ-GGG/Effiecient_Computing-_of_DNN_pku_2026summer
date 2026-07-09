# Implementation 02: Direct Conv

## 1. Loop Reordering

### 1D 卷积数据流与缓存访问模式
在一维卷积的硬件或底层软件设计中，通过调换循环的嵌套顺序（Loop Reordering），可以演化出两种截然不同的典型数据流（Dataflow）模式，它们的缓存访问行为存在本质差异：

* **输出驻留数据流 (Output Stationary, OS)**：
  * **逻辑顺序**：外层遍历输出坐标 $q$，内层遍历卷积核尺寸 $s$。
  * **特点**：当前计算的输出单元 $OA[q]$ 会在一段时间内静态驻留在寄存器或本地累加器中，在此期间，对应的输入数据和权重数据不断被加载并累加到该输出点上。
* **权重驻留数据流 (Weight Stationary, WS)**：
  * **逻辑顺序**：外层遍历卷积核内部坐标 $s$，内层遍历整个输出空间 $q$。
  * **特点**：特定的权重值 $W[s]$ 一旦被加载，就会长时间静态驻留在硬件单元或寄存器中，被后续一系列连续通过的输入流元素共同复用。

### 矩阵乘法 (GEMM) 计算数据流对比
将二维卷积或矩阵计算映射为通用矩阵乘法（$C[m,n] += A[m,k] \times B[k,n]$）时，基于不同的三重循环组合（$m, n, k$），其底层硬件的复用特征和求交效率存在如下明显的对比：

| 数据流类型 (Dataflow) | 核心循环逻辑 | 输入复用 (Input reuse B) | 输出复用 (Output reuse C) | 索引求交效率 | 部分和粒度 (Psum granularity) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **内积型 (Inner-product)** | $m \rightarrow n \rightarrow k$ | 较差 (Poor) | 极佳 (Excellent) | 低效 (Inefficient) | 标量 (Scalar) |
| **外积型 (Outer-product)** | $k \rightarrow m \rightarrow n$ | 极佳 (Excellent) | 较差 (Poor) | 高效 (Efficient) | 矩阵 (Matrix) |
| **行基准型 (Row-based)** | $m \rightarrow k \rightarrow n$ | 较差 (Poor) | 良好 (Good) | 高效 (Efficient) | 向量 (Vector) |

---

## 2. Direct Convolution

### 基础 7 层嵌套循环实现
在多通道的 3D 卷积场景中，直接卷积（Direct Convolution）严格按照数学定义，通过对样本（Batch）、输出通道、空间坐标以及输入通道、卷积核窗口进行 7 层繁琐的循环嵌套来实现：

```cpp
for (int n = 0; n < N; n++) {
    for (int k = 0; k < K; k++) {
        for (int p = 0; p < P; p++) {
            for (int q = 0; q < Q; q++) {
                OA[n][k][p][q] = 0; // 初始化当前输出特征点
                for (int r = 0; r < R; r++) {
                    for (int s = 0; s < S; s++) {
                        for (int c = 0; c < C; c++) {
                            int h = p * stride - pad + r;
                            int w = q * stride - pad + s;
                            OA[n][k][p][q] += IA[n][c][h][w] * W[k][c][r][s];
                        }
                    }
                }
            }
        }
    }
}