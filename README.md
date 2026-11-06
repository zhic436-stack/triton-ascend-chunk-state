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

把 reference 里「逐 chunk × 逐 head 的数千次小 einsum」融合成**一次 kernel launch**，核心是让 B 的重复搬运消失、让 Cube 吃满：

1. **按 group 复用 B + head 拼进 M 维**：同一 group 内相邻 `HB=2` 个 head 共享同一块 `B`，且它们在 `x` 中首尾相接，所以一次 `[BK, HB*BP]` 的**连续**加载就覆盖 2 个 head，一次 `dot((HB*BP, BK), (BK, BN))` 同时算完 2 个 head——B 只搬一次（理论 B 流量 16 倍冗余 → 8 倍）。
2. **地址必须仿射**：所有列偏移只用 `pp*BLOCK_P + arange(...)`。一旦出现 `arange(HB*P) % BLOCK_P` 这类非仿射下标，triton-ascend 会把整块 DMA 降级成逐元素 gather（实测慢 250~5000 倍）。
3. **不用 3D reshape**：triton-ascend 3.6 对 `tl.reshape` 到 3D 不友好；不同 head 的 scale 用 `tl.where` 按列选择，纯 2D 广播。
4. **scale 乘进 x 而非 B**：`scale = exp(min(dA_last-dA,0))*dt` 是沿 k 的一维向量；x tile 宽度只有 B 的一半，fp32 临时量更省，算完 cast bf16 送 Cube。
5. **连续 tile 调度**：每个 AI Core 拿一段连续的 `(chunk, group, head-pair, P块, N块)` tile（而非 stride 跳着拿），让相邻 tile 共享 `(c,g)` → B 命中 L2。
6. **BK=128**、`acc` 全程 fp32、最后一次 store 成 fp32 states；尾 chunk 用 `cu_chunk_seqlens` 的 `Lc` 做 mask，不读越界 token。

## 3. 优化历程（实测数据）

| 版本 | 结构 | case1 | case2 | avg |
| --- | --- | --- | --- | --- |
| v1 | 3D grid `(nchunks*H, P/BP, N/BN)`，per-head 重读 B，BP=BN=64/BK=32 | 32.46x | 34.68x | ~33x |
| v2 | persistent(20 核) + 双 head 合批复用 B，BK=64/BN=128 | 89.50x | 109.23x | 99.36x |
| v3 | 拼 M 维一次 dot + BK=128 + 3D `tl.reshape` | 0.021x | 0.021x | 性能崩，放弃 |
| v4 | v2 结构，BK 64→128（不 reshape） | 126.82x | 176.98x | 151.90x |
| **v5（最终）** | 双 head 拼 M 维连续加载 + 仿射地址 + 连续 tile 调度 + scale×x + BK=128 | **107.05x** | **246.38x** | **176.71x** |

> v5 在多 chunk 主场景（case2）从 176.98x 提升到 246.38x（latency 0.1987ms → 0.1455ms），这对评审隐藏用例（多为多 chunk）更有价值；case1 单 chunk 受 kernel 启动开销主导（0.0418ms），加速比略降但绝对值已接近下限。

## 4. 精度验证

- **官方评测（npu-kernelbench）**：2/2 workloads PASSED（`atol=rtol=0.05`，matched_ratio≥0.99），`max_abs` 5.02e-3 / 5.58e-3，`max_rel` 9.55e-2 / 1.00e-1，`anti_hack` 干净。
- **CPU 仿真对拍（14/14 PASS）**：纯 torch 复刻本实现 tiled 逻辑，与官方 reference 对拍，覆盖主验收 shape、varlen `[256,88,212,203]`、`chunk_size=8/16/32/128`、`P=100/N=96` 非 2 幂、`ngroups=1`、H=3 自动回退；全部 `match=1.0000`。
- **NPU 回归 10/10 PASS**：prefill 2K/4K/8K、TP(H=16,G=1)、headdim=128、尾 chunk 768、varlen、P=100/N=96、cs=32。

## 5. 性能数据（Ascend 910B4）

| workload | 本实现 latency | reference latency | speedup |
| --- | --- | --- | --- |
| chunkstate-001（seqlen=256, 1 chunk） | 0.041785 ms | 4.473152 ms | **107.05x** |
| chunkstate-002（seqlen=2048, 8 chunks） | 0.145509 ms | 35.8499 ms | **246.38x** |
| **平均** | 中位 0.093647 ms | — | **176.71x** |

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
- `README.md`：本文档（`readme.md` 为同一内容的兼容副本）。
- `assets.png`：官方评测器自测截图（2/2 PASSED，avg 176.71x）。
