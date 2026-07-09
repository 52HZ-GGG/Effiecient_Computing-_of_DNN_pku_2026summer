# Implementation 05: CUDA

## 1. Introduction (引言)

### GPU 的核心优势与设计理念
在现代计算体系结构中，图形处理器（GPU）在相同的价格和功耗区间内，能够提供比中央处理器（CPU）高得多的指令吞吐量（Instruction throughput）和内存带宽（Memory bandwidth）。
* **多线程吞吐量**：CPU 旨在尽可能快地执行单个操作序列（线程），并行处理能力通常在几十个线程之间；而 GPU 专为并行处理成千上万个线程而设计，通过分摊单个线程的执行性能来换取庞大的总体吞吐量。
* **晶体管资源分配**：GPU 专为高度并行的计算量化设计，因此其芯片资源中，绝大多数晶体管被分配用于**数据处理（Data processing）**，而非大容量的缓存（Data caching）和复杂的流控制（Flow control）。
* **延迟隐藏机制**：相比于 CPU 依赖巨大的硬件 Cache 级联和高度复杂的预测、流控制逻辑来避免长周期的内存访问延迟，GPU 倾向于直接通过大量的并发计算本身来**隐藏内存访问延迟（Hide memory access latencies with computation）**。
* **异构系统融合**：一般而言，实际应用程序均包含并行部分和串行/多分支部分，因此系统通常设计为 CPU + GPU 的混合异构模式以最大化整体性能。对于具备极高并行度的计算应用，使用 GPU 能获得显著高于 CPU 的执行表现。

### CUDA 通用并行计算平台
* **定义与语言支持**：CUDA 是由 NVIDIA 推出的一种通用并行计算平台和编程模型，它利用 NVIDIA GPU 内部的并行计算引擎，以比传统 CPU 更高效的方式解决复杂的计算问题。CUDA 提供了一个完整的软件环境，允许开发人员直接使用标准的 C++ 语言作为高级编程语言进行开发，同时也支持 FORTRAN、DirectCompute、OpenACC 等其它语言或编译指令级标准。
* **GPU 计算应用生态体系**：
  * **库与中间件（Libraries and Middleware）**：包括专门针对深度学习与数学加速的 `cuDNN`、`TensorRT`、`cuFFT`、`cuBLAS`、`cuRAND`、`cuSPARSE`、`CULA`、`MAGMA`、`Thrust`、`NPP` 等。
  * **硬件架构演进（CUDA-Enabled NVIDIA GPUs）**：涵盖了从 Pascal 架构（算力 6.x）、Volta/Turing 架构（算力 7.x）到 Ampere 架构（算力 8.x）等一系列面向嵌入式、消费级、专业工作站和数据中心的硬件产品。

---

## 2. Programming Model (编程模型)

### 1. Kernels (核函数)
CUDA C++ 允许程序员定义被称为 **Kernel（核函数）** 的标准 C++ 函数。与普通的 C++ 函数被调用时只执行一次不同，Kernel 在被调用时，会由 $N$ 个不同的 CUDA 线程并行执行 $N$ 次。
* **声明说明符**：核函数使用 `__global__` 声明说明符进行定义。
* **执行配置语法**：在调用 Kernel 时，通过全新的 `<<< ... >>>` 执行配置语法（Execution Configuration）来显式指定执行该 Kernel 的 CUDA 线程数量及排布结构。
* **内置变量索引**：每个执行该 Kernel 的线程都会被分配一个在全局唯一的线程 ID，线程在 Kernel 内部可以通过内置的变量（如 `threadIdx`）直接访问该 ID。

### 2. Thread Hierarchy (线程层级结构)
为了贴合不同维度的物理问题（如一维向量、二维矩阵或三维空间体数据），内置变量 `threadIdx` 被设计为一个 3 维向量（由 `.x, .y, .z` 组成），从而将线程组织为 1D、2D 或 3D 的**线程块（Thread Block）**。

#### 线程索引（Thread ID）的计算映射规则
对于不同维度的 Thread Block，线程的物理一维 ID（Thread ID）与其三维索引（`x, y, z`）存在如下的直接映射关系：
* **一维线程块**：
  $$\text{Thread ID} = x$$
* **二维线程块（尺寸为 $D_x \times D_y$）**：
  $$\text{Thread ID} = x + y \cdot D_x$$
* **三维线程块（尺寸为 $D_x \times D_y \times D_z$）**：
  $$\text{Thread ID} = x + y \cdot D_x + z \cdot D_x \cdot D_y$$

#### 线程块的物理限制与网格（Grid）
* **硬件资源限制**：由于同一个线程块（Thread Block）内的所有线程都必须驻留在同一个流式多处理器（SM）核心上，并且需要共享该核心受限的硬件内存资源，因此每个 Block 的线程数存在严格上限。在当前的 GPU 硬件上，一个线程块最多只能包含 **1024 个线程**。
* **网格组织（Grid）**：当处理的数据体量超出单个 Block 的承载能力时，一个 Kernel 可以由多个形状相同的线程块共同执行。这些线程块被进一步组织为一维、二维或三维的**网格（Grid）**。
* **网格与块的尺寸和索引内置变量**：
  * `blockIdx`：内置变量，用于在 Grid 中唯一确定当前线程块的 1D/2D/3D 索引。
  * `blockDim`：内置变量，用于在 Kernel 内部获取当前线程块的具体维度尺寸。
* **独立执行要求**：CUDA 编程模型严格要求所有的线程块必须能够以**完全独立**的方式执行——即无论以何种顺序、串行还是并发执行，都不允许影响最终结果。这种独立性允许硬件调度器根据芯片核心数量自由调度 Block，从而实现自动的性能弹性扩展。

#### 块内协作与同步
同一个 Thread Block 内的线程可以通过**共享内存（Shared Memory）**来共享数据，并通过调用内置的屏障同步函数 `__syncthreads()` 来协同内存访问。当线程执行到 `__syncthreads()` 时，块内的所有线程都必须在此等待，直到全部线程都到达该点后才允许继续向下执行。

### 3. Thread Block Clusters (线程块集群)
从 NVIDIA Compute Capability 9.0 架构开始，CUDA 在线程和线程块之上引入了一个全新的可选层级——**线程块集群（Thread Block Cluster）**