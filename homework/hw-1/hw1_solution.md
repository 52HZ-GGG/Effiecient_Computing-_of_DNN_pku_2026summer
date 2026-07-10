# Homework 1 - 深度学习中的高效计算方法

**Name:** 
**ID:** 

---

## Q1 (20%) Multiple Choice Questions

*(Each question may have one or multiple answers.)*

### (1)
For a convolution kernel with kernel size 3, stride 1, what is the zero padding number to keep the output feature map size unchanged?

**Answer: (B) 1**

**Explanation:**
The output size formula is: $P = \frac{H - R + 2 \cdot pad}{stride} + 1$

To keep output size unchanged ($P = H$), with $R = 3$ and $stride = 1$:
$$H = \frac{H - 3 + 2 \cdot pad}{1} + 1$$
$$H = H - 3 + 2 \cdot pad + 1$$
$$2 \cdot pad - 2 = 0$$
$$pad = 1$$

---

### (2)
Why AlexNet is large in size, but small in operations?

**Answer: (A) Special FC layers**

**Explanation:**
AlexNet has three large fully-connected (FC) layers at the end (with 4096, 4096, and 1000 neurons). FC layers contain a huge number of parameters (weights) but involve relatively fewer multiply-accumulate operations compared to convolutional layers. For example, the FC layer 4096→4096 has $4096 \times 4096 \approx 16.8M$ parameters but only $16.8M$ FLOPs per forward pass, whereas a conv layer with fewer parameters can generate many more operations due to spatial sliding. The large parameter count of FC layers dominates the model size while contributing relatively little to the total computational cost.

---

### (3)
In memory-efficient convolution (MEC), for an $n \times n$ kernels, at most how many times an input feature map value will be duplicated?

**Answer: (A) $n$**

**Explanation:**
In the standard im2col method, each input pixel is duplicated at most $n^2$ times because the pixel participates in up to $n \times n$ different sliding window positions (for stride 1). MEC (Memory-Efficient Convolution) reduces this duplication by processing the convolution in stages with shared intermediate lowered matrices. As stated in the lecture notes, MEC reduces the duplication factor from $n^2$ to $n$.

---

### (4)
The purpose/motivation of systolic array design is to:

**Answer: (A), (C), (D)**

**Explanation:**
Systolic arrays are designed with the following key motivations:
- **(A) Make on-chip computation faster**: By organizing processing elements (PEs) in a regular grid with local interconnects, data flows rhythmically through the array, enabling high-throughput parallel computation.
- **(C) Enable pipeline in matrix computation**: The defining characteristic of systolic arrays is their pipelined data flow — data items propagate through the array in a wave-like fashion, with each PE performing a simple operation per cycle.
- **(D) Reuse all loaded data**: Each data element loaded from memory is used multiple times as it propagates through adjacent PEs, maximizing data reuse and minimizing expensive memory accesses.

**(B)** is incorrect — systolic arrays aim to *reduce* memory traffic, not load more data from memory.

---

### (5)
Which of the following is NOT included in Sparse convolutions?

**Answer: (C) Utilizing dense connections between layers**

**Explanation:**
Sparse convolutions are specifically designed to:
- **(A)** Process only non-zero elements (skipping zero-valued inputs/weights)
- **(B)** Reduce memory footprint by not storing zero elements
- **(D)** Decrease computational requirements by avoiding unnecessary multiply-accumulate operations

**(C)** "Utilizing dense connections between layers" is the opposite of what sparse convolutions do — they explicitly avoid dense connections to maintain sparsity throughout the network.

---

### (6)
Which of the following matrix decomposition methods can be used for accelerating DNNs?

**Answer: (A), (B), (C)** — All of the above

**Explanation:**
All three decomposition methods can be applied to accelerate DNNs:
- **(A) SVD (Singular Value Decomposition)**: Decomposes a weight matrix $W \approx U\Sigma V^T$. By keeping only the top-$k$ singular values, a fully-connected layer can be replaced by two smaller layers, reducing both parameters and computation. This is the classic low-rank approximation approach discussed in the lecture.
- **(B) CP Decomposition (CANDECOMP/PARAFAC)**: A tensor decomposition method that factorizes a tensor into a sum of rank-1 components. It can be applied to decompose convolutional kernels (which are 4D tensors) to reduce computation.
- **(C) Tucker Decomposition**: Another tensor decomposition method that decomposes a tensor into a core tensor multiplied by factor matrices along each mode. It is also widely used for accelerating convolutional layers.

---

### (7)
What is the advantage of Strassen algorithm?

**Answer: (A) Better computation complexity**

**Explanation:**
The Strassen algorithm reduces matrix multiplication complexity from $O(n^3)$ to $O(n^{\log_2 7}) \approx O(n^{2.807})$. This is achieved by reducing the number of sub-matrix multiplications from 8 to 7 (at the cost of additional matrix additions).

**(B)** is incorrect — Strassen actually has *worse* memory access patterns due to its recursive nature and irregular data access (as noted in the lecture: "无法并行化，访存有很大问题").

**(C)** is incorrect — Strassen has higher constant-factor computation overhead (more additions/subtractions) compared to standard matrix multiplication.

---

## Q2 (15%) Memory Analysis for Convolution Methods

**Given parameters:**
- Batch size $N = 4$
- Input channels $C = 16$
- Feature map size $H \times W = 32 \times 32$
- Output channels $K = 32$
- Kernel size $F \times F = 3 \times 3$
- Stride $S = 1$, Padding $P = 1$
- Data type: float32 (4 bytes/element)

**Output dimensions:**
$$P_{out} = \frac{H + 2P - F}{S} + 1 = \frac{32 + 2 - 3}{1} + 1 = 32$$
$$Q_{out} = \frac{W + 2P - F}{S} + 1 = \frac{32 + 2 - 3}{1} + 1 = 32$$

**Basic memory usage:**
- Input: $N \times C \times H \times W \times 4 = 4 \times 16 \times 32 \times 32 \times 4 = 262,144$ bytes $\approx 256$ KB
- Kernel: $K \times C \times F \times F \times 4 = 32 \times 16 \times 9 \times 4 = 18,432$ bytes $\approx 18$ KB
- Output: $N \times K \times P_{out} \times Q_{out} \times 4 = 4 \times 32 \times 32 \times 32 \times 4 = 524,288$ bytes $\approx 512$ KB

---

### (a) im2col Method

**Lowered matrix dimensions:**
- Each convolution patch: $F \times F \times C = 3 \times 3 \times 16 = 144$ elements (this determines the number of **rows**)
- Number of patches: $N \times P_{out} \times Q_{out} = 4 \times 32 \times 32 = 4,096$ (this determines the number of **columns**)
- Lowered matrix size: $\boxed{144 \times 4,096}$

**Extra memory for lowered matrix:**
$$144 \times 4,096 \times 4 = 2,359,296 \text{ bytes} \approx 2.25 \text{ MB}$$

**Total memory:**
$$256 \text{ KB} + 18 \text{ KB} + 2,304 \text{ KB} + 512 \text{ KB} = 3,090 \text{ KB} \approx 3.02 \text{ MB}$$

**Feasibility: NOT feasible.** The total memory requirement (≈ 3.02 MB) exceeds the system memory limit of 2 MB. The im2col lowered matrix alone consumes ~2.25 MB, which already exceeds the budget.

---

### (b) Memory-Efficient Convolution (MEC) Method

MEC reduces data duplication by processing the convolution in stages with shared intermediate matrices. The key insight is that input data is duplicated at most $F = 3$ times (instead of $F^2 = 9$ times in im2col).

**Lowered matrix dimensions:**
- Rows: $C \times F = 16 \times 3 = 48$ (one row per input channel × kernel row)
- Columns: $N \times H \times W = 4 \times 32 \times 32 = 4,096$ (approximately the input spatial size)
- Lowered matrix size: $\boxed{48 \times 4,096}$

**Extra memory for lowered matrix:**
$$48 \times 4,096 \times 4 = 786,432 \text{ bytes} \approx 768 \text{ KB}$$

**Total memory:**
$$256 \text{ KB} + 18 \text{ KB} + 768 \text{ KB} + 512 \text{ KB} = 1,554 \text{ KB} \approx 1.52 \text{ MB}$$

**Feasibility: Feasible.** The total memory requirement (≈ 1.52 MB) is well within the 2 MB system limit, with ~0.48 MB of headroom.

---

### (c) Parallel Thread Utilization (4 threads)

**im2col with 4 threads:**
- **im2col transformation phase**: The im2col operation over each batch item can be parallelized. With 4 batch items and 4 threads, assign 1 batch per thread. Each thread independently lowers its input feature map.
- **GEMM phase**: The matrix multiplication $W_{K \times (F^2 C)} \times X_{(F^2 C) \times N P_{out} Q_{out}}$ can be parallelized by splitting the output columns across threads. Each thread computes $144/4 = 36$ output rows per batch.
- **Limitation**: The large memory footprint (~2.25 MB for the lowered matrix alone) means each thread needs access to a shared large buffer, potentially causing cache thrashing.

**MEC with 4 threads:**
- MEC is inherently designed for parallelism. The lowered sub-matrices are independent and can be processed concurrently.
- **Per-batch parallelism**: Assign each batch item ($N=4$) to one thread. Each thread independently:
  1. Lowers its portion of the input (much smaller per-thread memory: $48 \times 1024 \times 4 = 192$ KB)
  2. Performs `sgemm` on its lowered matrix with the shared kernel matrix
- **Spatial parallelism** (alternative): Split the spatial dimensions ($H \times W$) across threads within each batch. The shared nature of MEC's lowered matrix makes spatial partitioning efficient.
- **Advantage**: The smaller per-thread working set (~192 KB) fits easily in L2/L3 cache, enabling better cache locality and higher parallel efficiency compared to im2col.

---

## Q3 (15%) im2col Sparse Matrix Representation

Given:
$$X = \begin{bmatrix} 4 & 0 & 0 & 0 \\ 0 & 0 & 3 & 0 \\ 0 & 0 & 0 & 0 \\ -1 & 0 & 0 & 1 \end{bmatrix}, \quad W = \begin{bmatrix} 0 & 0 & 1 \\ -1 & 0 & 0 \\ 0 & 0 & 0 \end{bmatrix}$$

Stride $S = 1$, no padding. Output size: $P = Q = \frac{4-3}{1} + 1 = 2$, so output is $2 \times 2$.

The convolution has 4 output positions: $(0,0), (0,1), (1,0), (1,1)$.

---

### (a) im2col form $\hat{X} \times \hat{W}$

Here $\hat{W}$ is the kernel flattened to a **column** vector ($9 \times 1$), and $\hat{X}$ is the im2col matrix where each **row** corresponds to one output position ($4 \times 9$).

**$\hat{W}$ (kernel flattened, column vector $9 \times 1$):**
$$\hat{W} = \begin{bmatrix} W_{0,0} \\ W_{0,1} \\ W_{0,2} \\ W_{1,0} \\ W_{1,1} \\ W_{1,2} \\ W_{2,0} \\ W_{2,1} \\ W_{2,2} \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \\ 1 \\ -1 \\ 0 \\ 0 \\ 0 \\ 0 \\ 0 \end{bmatrix}$$

**$\hat{X}$ (im2col matrix, $4 \times 9$):**
Each row $i$ corresponds to output position $(p_i, q_i)$, containing the flattened $3 \times 3$ patch from the input:

$$\hat{X} = \begin{bmatrix}
4 & 0 & 0 & 0 & 0 & 3 & 0 & 0 & 0 \\  % (0,0): X[0:3,0:3]
0 & 0 & 0 & 0 & 3 & 0 & 0 & 0 & 0 \\  % (0,1): X[0:3,1:4]
0 & 0 & 3 & 0 & 0 & 0 & -1 & 0 & 0 \\ % (1,0): X[1:4,0:3]
0 & 3 & 0 & 0 & 0 & 0 & 0 & 0 & 1    % (1,1): X[1:4,1:4]
\end{bmatrix}$$

**Sparse representation for $\hat{X}$:**
Since $\hat{X}$ is accessed **row-by-row** (each row is multiplied by the entire $\hat{W}$), **CSR (Compressed Sparse Row)** format is most appropriate.

CSR encoding of $\hat{X}$:
```
values        = [4, 3, 3, 3, -1, 3, 1]
col_indices   = [0, 5, 4, 2, 6,  1, 8]
row_pointers  = [0, 2, 3, 5, 7]
```

| Row | Non-zeros | (col, val) pairs |
|-----|-----------|-------------------|
| 0   | 2         | (0,4), (5,3)     |
| 1   | 1         | (4,3)            |
| 2   | 2         | (2,3), (6,-1)    |
| 3   | 2         | (1,3), (8,1)     |

**Sparse representation for $\hat{W}$:**
$\hat{W}$ is a column vector accessed by index. Since it's very sparse (only 2 non-zeros), a simple **coordinate list (COO)** or just an array of (index, value) pairs suffices:
```
W_nonzero = [(2, 1), (3, -1)]
```

---

### (b) im2col form $\hat{W} \times \hat{X}$

Here $\hat{W}$ is the kernel flattened to a **row** vector ($1 \times 9$), and $\hat{X}$ is the im2col matrix where each **column** corresponds to one output position ($9 \times 4$).

**$\hat{W}$ (kernel flattened, row vector $1 \times 9$):**
$$\hat{W} = \begin{bmatrix} 0 & 0 & 1 & -1 & 0 & 0 & 0 & 0 & 0 \end{bmatrix}$$

**$\hat{X}$ (im2col matrix, $9 \times 4$):**
Each column corresponds to one output position, containing the flattened patch:

$$\hat{X} = \begin{bmatrix}
4 & 0 & 0 & 0 \\  % W[0,0] position in patch
0 & 0 & 0 & 3 \\  % W[0,1]
0 & 0 & 3 & 0 \\  % W[0,2]
0 & 0 & 0 & 0 \\  % W[1,0]
0 & 3 & 0 & 0 \\  % W[1,1]
3 & 0 & 0 & 0 \\  % W[1,2]
0 & 0 & -1 & 0 \\ % W[2,0]
0 & 0 & 0 & 0 \\  % W[2,1]
0 & 0 & 0 & 1    % W[2,2]
\end{bmatrix}$$

**Sparse representation for $\hat{W}$:**
$\hat{W}$ is a row vector. Since we access it by rows for $\hat{W} \times \hat{X}$, **CSR (Compressed Sparse Row)** is appropriate:
```
values       = [1, -1]
col_indices  = [2, 3]
row_pointers = [0, 2]
```

**Sparse representation for $\hat{X}$:**
$\hat{X}$ is accessed by **rows** in the multiplication $\hat{W} \times \hat{X}$ (row $j$ of $\hat{X}$ multiplies with element $j$ of $\hat{W}$). Since $\hat{W}$ only has non-zeros at indices 2 and 3, we truly only need rows 2 and 3 of $\hat{X}$. **CSR** is the natural choice:

CSR encoding of $\hat{X}$:
```
values        = [4, 3, 3, 3, -1, 3, 1]
col_indices   = [0, 3, 2, 1, 2,  1, 3]
row_pointers  = [0, 1, 2, 3, 3, 4, 5, 6, 6, 7]
```

| Row | Non-zeros | (col, val) |
|-----|-----------|------------|
| 0   | 1         | (0, 4)     |
| 1   | 1         | (3, 3)     |
| 2   | 1         | (2, 3)     |
| 3   | 0         | —          |
| 4   | 1         | (1, 3)     |
| 5   | 1         | (0, 3)     |
| 6   | 1         | (2, -1)    |
| 7   | 0         | —          |
| 8   | 1         | (3, 1)     |

---

### (c) Which im2col implementation is better?

**Answer: Form (b) $\hat{W} \times \hat{X}$ is better.**

**Reasons:**

1. **Exploitation of kernel sparsity**: $\hat{W}$ has only 2 non-zero elements out of 9. In form (b) $\hat{W} \times \hat{X}$, we only need to process rows 2 and 3 of $\hat{X}$ (corresponding to the non-zero entries of $\hat{W}$). This means only $2 \times 4 = 8$ scalar multiplications are needed instead of the full $9 \times 4 = 36$.

2. **Efficient row access with CSR**: CSR format enables $O(1)$ access to any row of $\hat{X}$ via `row_pointers`. When $\hat{W}$ tells us it only needs rows at indices 2 and 3, we can jump directly to those rows without scanning the entire matrix.

3. **Contrast with form (a)**: In $\hat{X} \times \hat{W}$, the computation for each row $i$ of $\hat{X}$ requires checking which elements of $\hat{W}$ are non-zero. With CSR-stored $\hat{X}$, we must iterate over all non-zero entries and check if their column index matches a non-zero position in $\hat{W}$ — requiring either a lookup table or repeated scanning. This is less efficient than the direct row-skipping in form (b).

4. **General principle**: When multiplying a sparse matrix by a sparse vector/matrix, placing the sparser operand on the **left** allows us to skip entire rows of the right operand, which aligns well with CSR's row-oriented access pattern.

---

## Q4 (10%) Submanifold Sparse Convolution Rulebook

**Given (from Figure 1):**
- Input feature map: $5 \times 5 \times 3$ (Height $H=5$, Width $W=5$, Channels $C=3$)
- **Two** active positions A, both with pixel value **1** in all 3 channels:
  - $A_1$ at coordinates $(h=0, w=0)$
  - $A_2$ at coordinates $(h=1, w=2)$
- All other spatial positions have value 0 in all channels.
- Convolution kernel: size $3 \times 3$, output channels $K = 2$, stride $S = 1$, no padding.

### Step 1: Build Input Hash Map

Map each active **spatial** position to a unique index. The channel dimension (C=3) is not part of the hash map key — instead, at each active position, we store a feature vector of length $C$.

| in_idx | (h, w)  | Feature vector (3 channels) |
|--------|---------|----------------------------|
| 0      | (0, 0)  | $[1, 1, 1]^{\top}$        |
| 1      | (1, 2)  | $[1, 1, 1]^{\top}$        |

---

### Step 2: Build Output Hash Map

In **submanifold sparse convolution**, output is **only** generated at spatial positions where the input is active (the "active site" restriction). Since we have 2 active input positions and $K = 2$ output channels:

| out_idx | (p, q, k)   |
|---------|-------------|
| 0       | $(0, 0, k{=}0)$ |
| 1       | $(0, 0, k{=}1)$ |
| 2       | $(1, 2, k{=}0)$ |
| 3       | $(1, 2, k{=}1)$ |

Total: $2 \text{ positions} \times 2 \text{ output channels} = 4$ output entries.

---

### Step 3: Construct the Rulebook

The rulebook maps $(\text{kernel\_offset}, \text{in\_idx}) \to \text{out\_idx}$. For a $3 \times 3$ kernel, there are 9 offsets: $\{(-1,-1), (-1,0), (-1,1), (0,-1), (0,0), (0,1), (1,-1), (1,0), (1,1)\}$.

**Construction procedure:** For each active output position $(p, q)$ (from the output hash map), and for each kernel offset $(k_h, k_w)$, check if the corresponding input position $(p + k_h,\; q + k_w)$ is active (exists in the input hash map). If yes, create a rule.

#### Detailed trace for all offsets:

**$A_1 = (0,0)$ — output positions at $(0,0)$ for $k=0,1$ (out_idx = 0, 1):**

| Offset $(k_h, k_w)$ | Input pos $(0+k_h, 0+k_w)$ | In bounds? | Active? | Rule? |
|---------------------|----------------------------|------------|---------|-------|
| $(-1,-1)$ | $(-1,-1)$ | ❌ | — | — |
| $(-1, 0)$ | $(-1, 0)$ | ❌ | — | — |
| $(-1, 1)$ | $(-1, 1)$ | ❌ | — | — |
| $(0, -1)$ | $(0, -1)$ | ❌ | — | — |
| **$(0, 0)$** | **$(0, 0)$** | ✅ | ✅ (A₁) | **in=0 → out=0,1** |
| $(0, 1)$ | $(0, 1)$ | ✅ | ❌ | — |
| $(1, -1)$ | $(1, -1)$ | ❌ | — | — |
| $(1, 0)$ | $(1, 0)$ | ✅ | ❌ | — |
| $(1, 1)$ | $(1, 1)$ | ✅ | ❌ | — |

**$A_2 = (1,2)$ — output positions at $(1,2)$ for $k=0,1$ (out_idx = 2, 3):**

| Offset $(k_h, k_w)$ | Input pos $(1+k_h, 2+k_w)$ | In bounds? | Active? | Rule? |
|---------------------|----------------------------|------------|---------|-------|
| $(-1,-1)$ | $(0, 1)$ | ✅ | ❌ | — |
| $(-1, 0)$ | $(0, 2)$ | ✅ | ❌ | — |
| $(-1, 1)$ | $(0, 3)$ | ✅ | ❌ | — |
| $(0, -1)$ | $(1, 1)$ | ✅ | ❌ | — |
| **$(0, 0)$** | **$(1, 2)$** | ✅ | ✅ (A₂) | **in=1 → out=2,3** |
| $(0, 1)$ | $(1, 3)$ | ✅ | ❌ | — |
| $(1, -1)$ | $(2, 1)$ | ✅ | ❌ | — |
| $(1, 0)$ | $(2, 2)$ | ✅ | ❌ | — |
| $(1, 1)$ | $(2, 3)$ | ✅ | ❌ | — |

**Key insight:** Since the Manhattan distance between $A_1$ and $A_2$ is $|1-0| + |2-0| = 3$, which exceeds the kernel radius ($\lfloor 3/2 \rfloor = 1$), the two active points' receptive fields **do not overlap**. Therefore, **only kernel offset $(0,0)$** generates rules.

#### Final Rulebook:

| Offset | Count | in_idx | out_idx |
|--------|-------|--------|---------|
| $(0, 0)$ | 0     | 0      | 0       |
|          | 1     | 0      | 1       |
|          | 2     | 1      | 2       |
|          | 3     | 1      | 3       |

> *All other 8 kernel offsets have **count = 0** (no rules) and are omitted from the table.*

**Compact form:**

| Offset | #Rules | in list | out list |
|--------|--------|---------|----------|
| $(0, 0)$ | 4    | $[0, 0, 1, 1]$ | $[0, 1, 2, 3]$ |

---

### Step 4: Computation Using the Rulebook

During inference, the rulebook drives the computation as follows:

For the **only active offset group** $(0, 0)$:

1. **Gather** input feature vectors (each of length $C=3$) for `in_idx` = 0 and 1:
   - $\text{features}[0] = [1, 1, 1]$ (from $A_1$)
   - $\text{features}[1] = [1, 1, 1]$ (from $A_2$)
   - Gathered matrix: $\mathbf{F} \in \mathbb{R}^{2 \times 3}$ (2 rules with unique in_idx, each with 3 channels)

2. **Gather** kernel weights for offset $(0,0)$ (the kernel center): $\mathbf{W}_{(0,0)} \in \mathbb{R}^{3 \times 2}$ (C=3 input channels × K=2 output channels)

3. **GEMM**: $\mathbf{O} = \mathbf{F} \times \mathbf{W}_{(0,0)} \in \mathbb{R}^{2 \times 2}$

4. **Scatter-accumulate** to output positions per the rulebook:
   - Rule 0: $\mathbf{O}[0, 0] \to output[0]$ (position $(0,0)$, channel $k{=}0$)
   - Rule 1: $\mathbf{O}[0, 1] \to output[1]$ (position $(0,0)$, channel $k{=}1$)
   - Rule 2: $\mathbf{O}[1, 0] \to output[2]$ (position $(1,2)$, channel $k{=}0$)
   - Rule 3: $\mathbf{O}[1, 1] \to output[3]$ (position $(1,2)$, channel $k{=}1$)

**Numerical example** (assuming a kernel with $W[k,c,1,1] = 1$ for all $k,c$):
- $output[0] = 1 \cdot 1 + 1 \cdot 1 + 1 \cdot 1 = 3$ (A₁, k=0)
- $output[1] = 1 \cdot 1 + 1 \cdot 1 + 1 \cdot 1 = 3$ (A₁, k=1)
- $output[2] = 1 \cdot 1 + 1 \cdot 1 + 1 \cdot 1 = 3$ (A₂, k=0)
- $output[3] = 1 \cdot 1 + 1 \cdot 1 + 1 \cdot 1 = 3$ (A₂, k=1)

---

### Discussion: Why Only One Offset?

The rulebook having only entries for $(0,0)$ might seem trivial, but it reflects the **defining property** of submanifold sparse convolution: when active points are spatially isolated (separation > kernel radius), each point only interacts with itself via the kernel center. This is exactly how the method preserves sparsity — it does **not** "dilate" active regions like standard sparse convolution would. In deeper networks where active points may become adjacent (e.g., after downsampling or when points naturally cluster), the rulebook would contain entries for additional offsets where receptive fields overlap.

---

## Q5 (15%) Eigenvalues and Eigenvectors

$$A = \begin{bmatrix} 4 & 0 \\ 3 & -5 \end{bmatrix}$$

### (a) Calculate the eigenvalues

The characteristic equation:
$$\det(A - \lambda I) = \det\begin{bmatrix} 4-\lambda & 0 \\ 3 & -5-\lambda \end{bmatrix} = (4-\lambda)(-5-\lambda) - 0 \cdot 3 = 0$$

$$(4-\lambda)(-5-\lambda) = 0$$

$$\boxed{\lambda_1 = 4, \quad \lambda_2 = -5}$$

---

### (b) Prove $A^{\top}A$ and $AA^{\top}$ have the same eigenvalues

**Proof:**

Let $\lambda \neq 0$ be a non-zero eigenvalue of $A^{\top}A$ with corresponding eigenvector $\mathbf{v} \neq 0$:
$$A^{\top}A\mathbf{v} = \lambda\mathbf{v}$$

Multiply both sides on the left by $A$:
$$A(A^{\top}A\mathbf{v}) = A(\lambda\mathbf{v})$$
$$(AA^{\top})(A\mathbf{v}) = \lambda(A\mathbf{v})$$

Now we need to verify that $A\mathbf{v} \neq 0$. Since $\lambda \neq 0$ and $\mathbf{v} \neq 0$:
$$A^{\top}A\mathbf{v} = \lambda\mathbf{v} \neq 0 \implies A\mathbf{v} \neq 0$$

Therefore, $\lambda$ is also an eigenvalue of $AA^{\top}$ with eigenvector $A\mathbf{v}$.

Conversely, if $\lambda$ is a non-zero eigenvalue of $AA^{\top}$ with eigenvector $\mathbf{u}$, then multiplying by $A^{\top}$ shows $\lambda$ is also an eigenvalue of $A^{\top}A$.

**For zero eigenvalues**: The multiplicities may differ. $\lambda = 0$ is an eigenvalue of $A^{\top}A$ iff $A$ has a non-trivial nullspace, and similarly for $AA^{\top}$. Since $\text{rank}(A^{\top}A) = \text{rank}(AA^{\top}) = \text{rank}(A)$, the number of non-zero eigenvalues (counted with multiplicity) is the same for both matrices.

**Conclusion:** $A^{\top}A$ and $AA^{\top}$ have exactly the same **non-zero** eigenvalues.

**Verification for this example:**
$$A^{\top}A = \begin{bmatrix} 4 & 3 \\ 0 & -5 \end{bmatrix}\begin{bmatrix} 4 & 0 \\ 3 & -5 \end{bmatrix} = \begin{bmatrix} 25 & -15 \\ -15 & 25 \end{bmatrix}$$

Eigenvalues of $A^{\top}A$: $\det\begin{bmatrix}25-\lambda & -15 \\ -15 & 25-\lambda\end{bmatrix} = (25-\lambda)^2 - 225 = 0$, giving $\lambda = 10, 40$.

$$AA^{\top} = \begin{bmatrix} 4 & 0 \\ 3 & -5 \end{bmatrix}\begin{bmatrix} 4 & 3 \\ 0 & -5 \end{bmatrix} = \begin{bmatrix} 16 & 12 \\ 12 & 34 \end{bmatrix}$$

Eigenvalues of $AA^{\top}$: $\det\begin{bmatrix}16-\lambda & 12 \\ 12 & 34-\lambda\end{bmatrix} = (16-\lambda)(34-\lambda) - 144 = 0$, giving $\lambda = 10, 40$.

Both have the same non-zero eigenvalues $\{10, 40\}$. ✓

---

### (c) Power iteration method

**Initial guess:** $\mathbf{x}_0 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$ (not yet normalized)

The power method computes $\mathbf{x}_{k+1} = \frac{A\mathbf{x}_k}{\|A\mathbf{x}_k\|}$ and converges to the eigenvector corresponding to the dominant eigenvalue (largest in absolute value). Here $|\lambda_1| = 4$ and $|\lambda_2| = 5$, so the dominant eigenvalue is $-5$ (absolute value 5).

**Step 1:**
$$\mathbf{y}_1 = A\mathbf{x}_0 = \begin{bmatrix} 4 & 0 \\ 3 & -5 \end{bmatrix}\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 4 \\ -2 \end{bmatrix}$$

$$\|\mathbf{y}_1\|_2 = \sqrt{4^2 + (-2)^2} = \sqrt{20} = 2\sqrt{5}$$

$$\mathbf{x}_1 = \frac{\mathbf{y}_1}{\|\mathbf{y}_1\|} = \begin{bmatrix} \frac{4}{2\sqrt{5}} \\ \frac{-2}{2\sqrt{5}} \end{bmatrix} = \begin{bmatrix} \frac{2}{\sqrt{5}} \\ -\frac{1}{\sqrt{5}} \end{bmatrix} \approx \begin{bmatrix} 0.8944 \\ -0.4472 \end{bmatrix}$$

**Step 2:**
$$\mathbf{y}_2 = A\mathbf{x}_1 = \begin{bmatrix} 4 & 0 \\ 3 & -5 \end{bmatrix}\begin{bmatrix} \frac{2}{\sqrt{5}} \\ -\frac{1}{\sqrt{5}} \end{bmatrix} = \begin{bmatrix} \frac{8}{\sqrt{5}} \\ \frac{6+5}{\sqrt{5}} \end{bmatrix} = \begin{bmatrix} \frac{8}{\sqrt{5}} \\ \frac{11}{\sqrt{5}} \end{bmatrix}$$

$$\|\mathbf{y}_2\|_2 = \sqrt{\frac{64}{5} + \frac{121}{5}} = \sqrt{\frac{185}{5}} = \sqrt{37}$$

$$\mathbf{x}_2 = \frac{\mathbf{y}_2}{\|\mathbf{y}_2\|} = \begin{bmatrix} \frac{8}{\sqrt{185}} \\ \frac{11}{\sqrt{185}} \end{bmatrix} \approx \begin{bmatrix} 0.5882 \\ 0.8087 \end{bmatrix}$$

**Eigenvalue estimate after Step 2 (Rayleigh quotient):**
$$\lambda \approx \mathbf{x}_2^{\top} A \mathbf{x}_2$$

The sequence will converge toward $\lambda = -5$ with eigenvector proportional to $\begin{bmatrix} 0 \\ 1 \end{bmatrix}$ (since for $\lambda = -5$, solving $(A + 5I)\mathbf{v} = 0$ gives $9v_1 = 0 \implies v_1 = 0$, so $\mathbf{v} \propto [0, 1]^{\top}$).

**Note:** To find the second eigenvalue ($\lambda = 4$), we can use the **deflation method**: construct $A^* = A - \lambda_1 \mathbf{x}\mathbf{x}^{\top}$ (where $\lambda_1 = -5$ and $\mathbf{x}$ is its eigenvector) and re-apply the power method to $A^*$.

---

## Q6 (15%) Lasso Regression

$$\mathcal{L}(\mathbf{w}) = \sum_{i=1}^{n}(y^{i} - \mathbf{w}\mathbf{x}^{i})^{2} + \lambda\|\mathbf{w}\|_{1}$$

where $\mathbf{x}^{i} \in \mathbb{R}^{d}$, $y \in \mathbb{R}$, and $\mathbf{w} \in \mathbb{R}^{d}$.

### (a) Calculate $\nabla\mathcal{L}(\mathbf{w})$

In matrix form, let $\mathbf{X} \in \mathbb{R}^{n \times d}$ be the data matrix and $\mathbf{y} \in \mathbb{R}^{n}$ be the target vector:

$$\mathcal{L}(\mathbf{w}) = \|\mathbf{y} - \mathbf{X}\mathbf{w}\|_{2}^{2} + \lambda\|\mathbf{w}\|_{1}$$

The first term (MSE loss) gradient:
$$\nabla_{\mathbf{w}}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_{2}^{2} = -2\mathbf{X}^{\top}(\mathbf{y} - \mathbf{X}\mathbf{w})$$

The second term (L1 regularization): $|\mathbf{w}|_{1} = \sum_{j=1}^{d}|w_j|$ is not differentiable at $w_j = 0$. Using the **subgradient**:

$$\partial |w_j| = \begin{cases} \{1\} & w_j > 0 \\ [-1, 1] & w_j = 0 \\ \{-1\} & w_j < 0 \end{cases}$$

Therefore, the (sub)gradient is:

$$\boxed{\nabla\mathcal{L}(\mathbf{w}) = -2\mathbf{X}^{\top}(\mathbf{y} - \mathbf{X}\mathbf{w}) + \lambda \cdot \text{sign}(\mathbf{w})}$$

where $\text{sign}(w_j) \in \begin{cases} \{1\} & w_j > 0 \\ [-1, 1] & w_j = 0 \\ \{-1\} & w_j < 0 \end{cases}$

---

### (b) Can we use L0 norm to add sparsity?

**Answer: In principle yes, but practically no.**

The L0 norm $\|\mathbf{w}\|_0$ counts the number of non-zero elements in $\mathbf{w}$, which is the most direct measure of sparsity. Mathematically, we could formulate:

$$\mathcal{L}(\mathbf{w}) = \sum_{i=1}^{n}(y^{i} - \mathbf{w}\mathbf{x}^{i})^{2} + \lambda\|\mathbf{w}\|_0$$

**Why it's impractical:**

1. **NP-hardness**: The L0 optimization problem is combinatorial in nature. For $\mathbf{w} \in \mathbb{R}^{d}$, there are $2^{d}$ possible sparsity patterns to consider. This is an NP-hard problem and becomes intractable for even moderate $d$.

2. **Non-convexity**: The L0 norm is not convex, meaning any local minimum is not guaranteed to be global. Optimization algorithms can get stuck in poor local minima.

3. **Example**: Consider $d = 1000$ (a small neural network layer). The number of possible sparsity patterns is $2^{1000} \approx 10^{301}$, which is astronomically larger than the number of atoms in the observable universe ($\approx 10^{80}$). Exhaustive search is impossible.

The L1 norm (Lasso) is the **tightest convex relaxation** of the L0 norm, which is why it is used as a practical proxy.

---

### (c) Can gradient-based methods solve L0 optimization?

**Answer: No, gradient-based methods cannot directly solve L0 optimization.**

**Reason:**
The L0 "norm" has zero gradient almost everywhere:
$$\frac{\partial}{\partial w_j}\|\mathbf{w}\|_0 = 0 \quad \text{for all } w_j \neq 0$$

At $w_j = 0$, the gradient is undefined. This means gradient descent would see no signal from the L0 regularization term — weights would never be driven to exactly zero by the regularizer. The optimization landscape is discrete and flat almost everywhere, making gradient-based methods fundamentally unsuitable.

**Alternative methods for L0 optimization:**

| Method | Description |
|--------|-------------|
| **L1 Relaxation (Lasso)** | Replace $\|\mathbf{w}\|_0$ with $\|\mathbf{w}\|_1$ as a convex surrogate. This is the most common and practical approach. |
| **Greedy Methods** | Forward selection (add features one by one), backward elimination (remove features one by one). |
| **Matching Pursuit / OMP** | Iteratively select the feature most correlated with the residual. Orthogonal Matching Pursuit adds orthogonalization. |
| **Iterative Hard Thresholding (IHT)** | Gradient step followed by keeping only the top-$k$ largest magnitude coefficients, setting the rest to zero. |
| **Bayesian Methods** | Use spike-and-slab priors or ARD (Automatic Relevance Determination) to induce sparsity probabilistically. |
| **Genetic/Evolutionary Algorithms** | Treat the sparsity pattern as a binary mask and evolve it. Computationally expensive but can work for small problems. |

---

### (d) Closed-form solution to the single-variable Lasso

$$\min_{x}\left\{\frac{1}{2}(x - w)^{2} + \lambda|x|\right\}$$

Let $f(x) = \frac{1}{2}(x - w)^{2} + \lambda|x|$. We analyze three cases:

**Case 1: $x > 0$**
$$f(x) = \frac{1}{2}(x - w)^{2} + \lambda x$$
$$f'(x) = x - w + \lambda = 0 \implies x = w - \lambda$$
For validity ($x > 0$): $w - \lambda > 0 \implies w > \lambda$.

**Case 2: $x < 0$**
$$f(x) = \frac{1}{2}(x - w)^{2} - \lambda x$$
$$f'(x) = x - w - \lambda = 0 \implies x = w + \lambda$$
For validity ($x < 0$): $w + \lambda < 0 \implies w < -\lambda$.

**Case 3: $x = 0$**
At $x = 0$, the subgradient must contain 0:
$$0 \in \partial f(0) = \{0 - w + \lambda g : g \in [-1, 1]\} = [-w - \lambda, -w + \lambda]$$
This holds when: $-\lambda \leq w \leq \lambda$.

**Closed-form solution (Soft-Thresholding Operator):**

$$\boxed{x^{*} = \text{sign}(w) \cdot \max(|w| - \lambda, \; 0)}$$

Or equivalently:

$$x^{*} = \begin{cases} w - \lambda & \text{if } w > \lambda \\ 0 & \text{if } |w| \leq \lambda \\ w + \lambda & \text{if } w < -\lambda \end{cases}$$

This operator "shrinks" $w$ toward zero by $\lambda$, and sets it exactly to zero if $|w| \leq \lambda$. This is the fundamental mechanism by which L1 regularization induces sparsity.

---

## Q7 (10%) Group Lasso

$$\underset{\beta}{\operatorname{argmin}} \frac{1}{2}\|\mathbf{y} - \mathbf{X}\beta\|^{2} + \lambda\|\beta\|_{1}$$

### (a) Formulate Group Lasso with given groups

Given: $\beta$ has 10 elements, Group 1 = $\{\beta_1, \beta_2, \beta_3, \beta_4, \beta_5\}$, Group 2 = $\{\beta_6, \beta_7, \beta_8, \beta_9, \beta_{10}\}$.

The Group Lasso formulation replaces the element-wise L1 penalty with group-wise L2 penalties, then sums them with an L1-style penalty across groups:

$$\boxed{\underset{\beta}{\operatorname{argmin}} \frac{1}{2}\|\mathbf{y} - \mathbf{X}\beta\|_{2}^{2} + \lambda_1\|\beta_{(1)}\|_{2} + \lambda_2\|\beta_{(2)}\|_{2}}$$

where:
- $\beta_{(1)} = [\beta_1, \beta_2, \beta_3, \beta_4, \beta_5]^{\top} \in \mathbb{R}^{5}$
- $\beta_{(2)} = [\beta_6, \beta_7, \beta_8, \beta_9, \beta_{10}]^{\top} \in \mathbb{R}^{5}$
- $\|\beta_{(g)}\|_{2} = \sqrt{\sum_{j \in \text{Group}_g} \beta_j^{2}}$ is the L2 norm of each group

More generally, with a common regularization parameter $\lambda$:
$$\underset{\beta}{\operatorname{argmin}} \frac{1}{2}\|\mathbf{y} - \mathbf{X}\beta\|_{2}^{2} + \lambda\sum_{g=1}^{2}\|\beta_{(g)}\|_{2}$$

---

### (b) Group Lasso vs. Standard Lasso & Structured Sparsity

**Key Differences:**

| Aspect | Standard Lasso | Group Lasso |
|--------|---------------|-------------|
| **Penalty** | $\lambda\sum_{j}|\beta_j|$ | $\lambda\sum_{g}\|\beta_{(g)}\|_2$ |
| **Sparsity pattern** | Element-wise (individual coefficients) | Group-wise (entire groups together) |
| **Norm structure** | L1 only | L2 within groups, L1 across groups |
| **Selection behavior** | Selects individual features | Selects or discards entire groups |
| **Within-group behavior** | No coupling between features | L2 norm couples features within a group |

**How Group Lasso promotes structured sparsity:**

The composite penalty $\sum_g \|\beta_{(g)}\|_2$ behaves like:
- **L1 norm across groups**: Encourages sparsity at the group level — entire groups are set to zero.
- **L2 norm within groups**: Once a group is "active" (non-zero), the L2 penalty encourages all coefficients within that group to be non-zero, distributing the magnitude smoothly. This avoids the element-wise sparsity of standard Lasso within a group.

Mathematically, the subgradient of the Group Lasso penalty for group $g$:
$$\frac{\partial}{\partial \beta_{(g)}}\|\beta_{(g)}\|_2 = \begin{cases} \frac{\beta_{(g)}}{\|\beta_{(g)}\|_2} & \beta_{(g)} \neq 0 \\ \{\mathbf{u} : \|\mathbf{u}\|_2 \leq 1\} & \beta_{(g)} = 0 \end{cases}$$

When $\|\beta_{(g)}\|_2$ is small enough, the entire group is set to exactly zero (similar to how individual coefficients are zeroed in Lasso), but when non-zero, all elements in the group remain non-zero.

**Scenario in Neural Network Pruning:**

**Channel Pruning in CNNs:** Consider a convolutional layer with 64 output channels. Each channel's weights form a natural group:
- Group $g$ = all weights belonging to output channel $g$ (including all input channel connections and spatial kernel positions)
- Applying Group Lasso during training: $\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda\sum_{g=1}^{64}\|\mathbf{W}_{g}\|_2$
- **Result**: Unimportant channels have $\|\mathbf{W}_g\|_2 \to 0$ and can be entirely removed, while important channels retain all their weights.

This is much more hardware-friendly than element-wise (unstructured) sparsity because:
1. Removing an entire channel produces a **dense** smaller network that runs efficiently on standard hardware (GPUs, CPUs)
2. The pruned model has regular memory access patterns (no sparse matrix overhead)
3. No need for specialized sparse hardware or sparse matrix libraries
4. Direct reduction in both FLOPs and memory, proportional to the fraction of channels removed

Other examples include: neuron pruning (group = all incoming weights to a neuron), filter pruning, and layer-wise pruning (group = all weights in a layer, for neural architecture search).

---

## References

- Course Lecture Notes (01-10): GEMM, Direct Convolution, Winograd, Pruning, Sparse Convolution, Low-Rank Decomposition
- Implementation Notes: GEMM.md, Sparse-Conv.md
- Cho et al., "Memory-Efficient Convolution for Deep Neural Networks"
- Graham et al., "Submanifold Sparse Convolutional Networks" (CVPR 2018)
- Tibshirani, R. "Regression Shrinkage and Selection via the Lasso" (1996)
- Yuan & Lin, "Model Selection and Estimation in Regression with Grouped Variables" (2006)
