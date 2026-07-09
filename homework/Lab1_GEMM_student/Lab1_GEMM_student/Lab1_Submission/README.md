# Lab1 提交包 - GEMM 优化

**课程**: 深度学习中的高效计算方法  
**日期**: 2026-07-09

## 文件清单

| 文件 | 说明 |
|------|------|
| Lab1_Report.md | 完整实验报告（Q1/Q2/Q3 分析 + 性能数据 + 缓存行为分析） |
| Q2_im2col.cpp | Q2: im2col 卷积优化实现 |
| Q3_matmul_optimization.cpp | Q3: 通用参数化矩阵乘法缓存优化（3 种矩阵规模 + 自适应分块） |

## 编译与运行

### Q2

```bash
g++ Q2_im2col.cpp -o q2_im2col -std=c++17 -O3 -Wall && ./q2_im2col
```

### Q3（通用参数化优化）

```bash
g++ Q3_matmul_optimization.cpp -o q3_matmul -std=c++17 -O3 -Wall && ./q3_matmul
```

## 目录结构

```
Lab1_Submission/
├── Lab1_Report.md                   # 实验报告
├── Q2_im2col.cpp                    # Q2 im2col 卷积
├── Q3_matmul_optimization.cpp       # Q3 通用缓存优化
└── README.md                        # 本文件
```

