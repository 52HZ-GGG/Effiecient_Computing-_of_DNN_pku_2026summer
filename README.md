# 深度学习中的高效计算方法

这是一个关于深度学习高效计算的课程笔记和实验作业仓库，涵盖了从算法优化到硬件实现的完整技术体系。

## 📚 内容结构

### 核心概念
- [intro.md](intro.md) - 课程核心框架：Model 层（算法优化）与 Implementation 层（硬件实现）的宏观体系

### 📖 实现技术笔记 (implementation/)
深度学习高效计算的关键算法与优化方法：

- **[GEMM.md](implementation/GEMM.md)** - 通用矩阵乘法（General Matrix Multiplication）
- **[Direct-Conv.md](implementation/Direct-Conv.md)** - 直接卷积实现与循环优化
- **[Winograd.md](implementation/Winograd.md)** - Winograd 快速卷积算法（降低乘法复杂度）
- **[Im2Col](implementation/GEMM.md)** - 卷积到矩阵乘法的转换（基于 GEMM）
- **[Sparse-Conv.md](implementation/Sparse-Conv.md)** - 稀疏卷积与结构化稀疏优化
- **[CUDA.md](implementation/CUDA.md)** - CUDA 并行编程与硬件加速
- **[TVM.md](implementation/TVM.md)** - 张量虚拟机框架与自动代码生成

### 🔬 实验作业 (homework/)
- **Lab1_GEMM_student** - GEMM 优化实验
  - 基础实现 (matmul.cpp)
  - 优化版本 (matmul_optimized.cpp)
  - 高级优化 (matmul_advanced.cpp)
  - Im2Col 实现 (im2col.cpp)

## 🎯 核心思想

本课程围绕**"理论计算量"与"物理吞吐量"的博弈**展开：

- **Model 层**：从数学角度降低算术复杂度（Winograd、Strassen）、定义稀疏拓扑
- **Implementation 层**：从硬件角度优化内存局部性、并行调度、寄存器利用
- **协同设计**：通过 Model 和 Implementation 的紧密配合（如 2:4 结构化稀疏 + Tensor Core）实现最优性能

## 📝 快速导航

| 主题 | 文件 | 描述 |
|------|------|------|
| 矩阵乘法优化 | [GEMM.md](implementation/GEMM.md) | 矩阵乘法的多层优化策略 |
| 卷积实现 | [Direct-Conv.md](implementation/Direct-Conv.md) | 卷积核心计算与循环工程 |
| 快速算法 | [Winograd.md](implementation/Winograd.md) | 变换域算法与复杂度降低 |
| 稀疏加速 | [Sparse-Conv.md](implementation/Sparse-Conv.md) | 稀疏性利用与硬件支持 |
| 并行编程 | [CUDA.md](implementation/CUDA.md) | GPU 编程与硬件映射 |
| 编译框架 | [TVM.md](implementation/TVM.md) | 自动优化代码生成 |

## 💡 学习建议

1. 从 [intro.md](intro.md) 开始理解整体框架
2. 按需深入各技术模块了解具体优化方法
3. 通过 Lab1 GEMM 实验亲手实现并对比不同优化策略的性能差异

## 🔗 相关资源

- 硬件特性理解：存储墙、功耗墙、吞吐与带宽权衡
- 工程工具链：CUDA、TVM、MNN 推理框架
- 硬件架构：GPU Tensor Core、ASIC 加速器微架构

---

*这是一个持续更新的学习笔记和实验资料仓库。*
