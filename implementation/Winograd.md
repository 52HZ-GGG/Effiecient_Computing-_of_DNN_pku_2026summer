# Implementation 03: Winograd

## 1. Introduction

### 核心动机与背景
在现代计算硬件中，乘法操作（Multiplication）的硬件开销（包括面积、功耗及延迟）远大于加法操作（Addition）。
* **核心目标**：通过数学变换**减少乘法操作的数量（Reduce multiplication #）**，在算法设计中可以忽略或相对不在意加法的增加。
* **硬件背景**：传统的乘法过程在算术逻辑单元（ALU）中需要经过多次“乘数位判断”、“相加（Add）”与“右移（Shift right）”的迭代循环流程，其电路复杂度和执行周期显著高于单次加法。

---

## 2. Strassen 矩阵乘法

Strassen 算法是分治法减少乘法的经典代表，它突破了传统矩阵乘法 $O(n^3)$ 的复杂度下界：

### 计算原理（以 $2 \times 2$ 矩阵为例）
已知矩阵乘法：
$$\begin{bmatrix} C_{11} & C_{12} \\ C_{21} & C_{22} \end{bmatrix} = \begin{bmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{bmatrix} \begin{bmatrix} B_{11} & B_{12} \\ B_{21} & B_{22} \end{bmatrix}$$

传统方法需要 **8次乘法** 和 4次加法。而 Strassen 算法通过构造 7 个中间变量 $M_1$ 至 $M_7$，将乘法次数减少到 **7次**：
* $M_1 = (A_{11} + A_{22})(B_{11} + B_{22})$
* $M_2 = (A_{21} + A_{22})B_{11}$
* $M_3 = A_{11}(B_{12} - B_{22})$
* $M_4 = A_{22}(B_{21} - B_{11})$
* $M_5 = (A_{11} + A_{12})B_{22}$
* $M_6 = (A_{21} - A_{11})(B_{11} + B_{12})$
* $M_7 = (A_{12} - A_{22})(B_{21} + B_{22})$

最终输出矩阵的组合方式为：
* $C_{11} = M_1 + M_4 - M_5 + M_7$
* $C_{12} = M_3 + M_5$
* $C_{21} = M_2 + M_4$
* $C_{22} = M_1 - M_2 + M_3 + M_6$

### 渐进复杂度与局限性
* **复杂度**：通过递归调用，Strassen 算法的渐进时间复杂度降至 $O(n^{\log_2 7}) \approx O(n^{2.807})$。
* **缺点**：
  * 在矩阵规模较小时，额外引入的大量加法操作会导致常数项开销过大，得不偿失。
  * 变换过程破坏了数据的内存连续性，不适用于高密度的并行缓存架构。

---

## 3. Winograd 算法

Winograd 算法（通常指 $F(2,3)$ 等形式）是针对小卷积核（如 $3 \times 3$）在空间维度上减少乘法开销的终极利器。

### $F(2,3)$ 一维 Winograd 原理
对于输出尺寸为 2，卷积核尺寸为 3（需要输入尺寸为 $2+3-1=4$）的一维卷积，定义：
* 输入向量：$d = \begin{bmatrix} d_0 & d_1 & d_2 & d_3 \end{bmatrix}^T$
* 权重向量：$g = \begin{bmatrix} g_0 & g_1 & g_2 \end{bmatrix}^T$

传统直接计算需要 $2 \times 3 = 6$ 次乘法。Winograd 算法将其转化为：
$$Y = A^T \Big[ (Gg) \odot (B^Td) \Big]$$

其中 $\odot$ 表示点乘（Element-wise multiplication）。变换矩阵分别为：
$$B^T = \begin{bmatrix} 1 & 0 & -1 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & -1 & 1 & 0 \\ 0 & 1 & 0 & -1 \end{bmatrix}, \quad G = \begin{bmatrix} 1 & 0 & 0 \\ \frac{1}{2} & \frac{1}{2} & \frac{1}{2} \\ \frac{1}{2} & -\frac{1}{2} & \frac{1}{2} \\ 0 & 0 & 1 \end{bmatrix}, \quad A^T = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & -1 & 1 \end{bmatrix}$$

由于 $G$ 和 $B^T$ 中包含大量的 $1, -1, \frac{1}{2}$（$\frac{1}{2}$ 在计算机中可以通过低成本的位移 Shift 实现），这些前处理和后处理矩阵映射均不计入乘法开销。最终核心点乘只需 **4次乘法**，相比传统的 6 次，乘法次数减少了 **33.3%**。

### 二维 Winograd 算法扩展
二维 Winograd（如 $F(2\times2, 3\times3)$）可通过一维算子在空间上进行嵌套克罗内克积（Kronecker Product）变换得到：
$$Y = A^T \Big[ (GgG^T) \odot (B^TdB) \Big] A$$
此时，传统的 $2 \times 2 \times 3 \times 3 = 36$ 次乘法被缩减至 $4 \times 4 = 16$ 次乘法，乘法减少了 **55.6%**。

---

## 4. 高级优化与变体 (Advanced Winograd)

### MNN 框架中的优化 Winograd 机制
在阿里开源的移动端推理框架 MNN 中，Winograd 算法得到了更深度的工程落地：
* **块划分（Blockwise Process）**：将大图裁剪为多个小的重叠块，分别进行 $B^TdB$ 变换。
* **结合结构化特性的稀疏 Winograd (Sparse Winograd)**：由于 Winograd 变换将数据映射到了一个新的数学域（Winograd Domain），在变换后的域中，权重矩阵 $GgG^T$ 会表现出更高的稀疏性（Sparsity）。通过裁剪掉变换域中接近于 0 的权重值，可以在不损失精度的情况下，进一步成倍削减实际执行时的乘法计算量与功耗。