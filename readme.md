# 03 Mamba-2 分块状态算子（chunk_state_fwd）— Triton-Ascend 高性能实现

> 2026 昇腾 Triton 算子开发挑战赛 · 中级赛题 · 参赛者 zhichen1024
> 硬件：Ascend 910B4（AtomGit Notebook）· CANN 9.2.0-beta.2 · torch 2.9.0 + torch_npu 2.9.0.post9 · triton-ascend 3.6.0

## 1. 算子语义（以官方 `definition.json` reference 为唯一权威）

```
scale[h,c,k]    = exp(min(dA_cumsum[h,c,CS-1] - dA_cumsum[h,c,k], 0)) * dt[h,c,k]
states[c,h,p,n] = Σ_{k<Lc} x[s_c+k, h, p] * scale[h,c,k] * B[s_c+k, g(h), n]
g(h) = h // (nheads/ngroups),  s_c = cu_chunk_seqlens[c],  Lc = s_{c+1}-s_c
```

- 输入：`B[seqlen,G,N]` bf16、`x[seqlen,H,P]` bf16、`dt[H,nchunks,CS]` fp32、`dA_cumsum[H,nchunks,CS]` fp32、`cu_chunk_seqlens[nchunks+1]` int32
- 输出：`states[nchunks,H,P,N]` **fp32**
- 两个易错语义点：`min(·, 0)` 不可省（`dA_last-dA_cs` 可能为正，exp 会放大）；`dA_last` 固定取 `dA_cumsum[h,c,CS-1]`（不是 `Lc-1`）。

## 2. 设计思路

核心是把 reference 里「逐 chunk × 逐 head 的 4096 次小 einsum」融合成**一次 kernel launch**，让 Cube 单元吃满整块 `x^T @ (B·scale)` 的 GEMM：

1. **persistent kernel**：grid = `(num_aicore,)`（实机 20 核），核内 `for t in range(pid, total_tiles, NUM_CORES)` 把 `(chunk, group, head-pair, P 块, N 块)` tile 摊到 20 个核，消除 3D 大 grid 的调度开销。
2. **同组双 head 合批复用 B**：`ngroups=8 / nheads=128` 时同组 16 个 head 共享同一块 `B`。一个 tile 内合并 2 个 head，`B[BK,BN]` 只读一次、供两份 `[BP,BN]` fp32 acc 的 dot 复用，B 重读减半；`H/G` 为奇数时自动回退单 head。
3. **scale 乘进 B 而非 x**：`scale = exp(min(dA_last-dA,0))*dt` 是沿 k 的一维向量，乘到 `B` 的 `[BK,BN]` 行上，避免 `[BP,BK]` 二维广播与 3D reshape（这正是 v3 性能崩溃、v4 在同 BK=128 下反而最快的分水岭）。
4. **BK=128**：每个 k 块 `x` 以 `[128,64]`、`B` 以 `[128,128]` 载入，`tl.dot(tl.trans(x), bs, acc)` 走 Cube bf16 输入 / fp32 累加；accumulator 全程 fp32，仅 dot 输入 cast bf16。
5. **尾块与泛化**：所有 load/store 带 `mask`+`other=0`（`p<P`、`n<N`、`k<Lc` 三重 mask），支持 varlen 尾块、`P/N` 非 2 幂、`chunk_size∈{8..256}`；GQA 用 `g = h // (H//G)`。
6. 输出一次写回 fp32 `states`，无原子操作、无中间张量、无 Python 侧逐 chunk 循环。

## 3. 优化历程（实测数据）

| 版本 | 结构 | case1 | case2 | avg |
| --- | --- | --- | --- | --- |
| v1 | 3D grid `(nchunks*H, P/BP, N/BN)`，scale×x，BP=BN=64/BK=32 | 32.46x | 34.68x | ~33x |
| v2 | persistent(20 核) + 双 head 合批复用 B，scale×B，BK=64/BN=128 | 89.50x | 109.23x | 99.36x |
| v3 | 拼 M 维一次 dot + BK=128 + 3D `tl.reshape` | 0.021x | 0.021x | 性能崩，放弃 |
| **v4（最终）** | v2 结构，仅 BK 64→128（不 reshape） | **126.82x** | **176.98x** | **151.90x** |

## 4. 精度验证

- **官方评测（npu-kernelbench）**：2/2 workloads PASSED（`atol=rtol=0.05`，matched_ratio≥0.99），`max_abs` 5.76e-3 / 5.81e-3，`max_rel` 9.57e-2 / 9.43e-2，`anti_hack` 干净。
- **CPU 仿真对拍（12/12 PASS）**：纯 torch 复刻本实现 tiled 逻辑，与官方 reference 对拍，覆盖主验收 shape、varlen `[256,88,212,203]`、`chunk_size=8/16/32/128`、`P=100/N=96` 非 2 幂、`ngroups=1`、H=3 自动回退；全部 `match=1.0000`，`max_abs ≤ 6.35e-3`。

## 5. 性能数据（Ascend 910B4）

| workload | 本实现 latency | reference latency | speedup |
| --- | --- | --- | --- |
| chunkstate-001（seqlen=256, 1 chunk） | 0.034704 ms | 4.401111 ms | **126.82x** |
| chunkstate-002（seqlen=2048, 8 chunks） | 0.198680 ms | 35.1632 ms | **176.98x** |
| **平均** | 中位 0.116692 ms | — | **151.90x** |

对比基线：官方 `definition.json` 中 `chunk_state_fwd_golden`（fp32 逐 chunk einsum）。题面要求 >1.2x，本实现远超门槛。

## 6. 复现

```bash
# 1) 启动 AtomGit Notebook（Ascend A2 / 910B），装 CANN 9.2 + triton-ascend 3.6
# 2) 拉取公开评测集
git clone https://gitcode.com/linjianyong00111/Triton-1.git
# 3) 运行官方评测器（npu-kernelbench）
cd ascendc-kernelgen-data/npu-kernelbench
PYTHONPATH=src python3 -m npu_kernelbench.cli.main eval \
  "/path/to/Triton-1/公开案例题/Mamba-2 分块状态算子" \
  --solution solution.json --limit 2 --verbose
```

## 7. 文件

- `kernel.py`：算子实现，入口 `run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size)`，自包含（仅 torch/triton）。
- `readme.md`：本文档。
- `assets.png`：官方评测器自测截图（2/2 PASSED，avg 151.90x）。
