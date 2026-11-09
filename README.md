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

把 reference 里「逐 chunk × 逐 head 的数千次小 einsum」融合成**一次 kernel launch**，核心是消除 B 的重复搬运、把 k 维循环压到一次、并让相邻 head 的 x 以更宽的行进 DMA、最后按形状选不同 kernel 结构：

1. **B 常驻 UB + head 流式**：一个 tile = `(chunk, group, head-block)`，整个 chunk 的 `B[CS,N]` **只从 HBM 加载一次**并常驻 UB（2×[128,128] bf16 = 64KB），tile 内 head 逐个计算（每个 head 一个 `[BP,BN]` fp32 acc，算完立刻 store）。相比「每个 head 重读一次 B」的结构，B 的重复流量从 8~16 倍降到 1 倍。
2. **整 chunk 一次 dot（BK=256, NKB=1）**：`BK = min(256, next_pow2(CS))`，公开用例 CS=256 时一次 k 迭代覆盖整个 chunk，消掉第二次 k 循环和重复的 `dA/dt/exp` 读取（m1 288→431x）。
3. **scale 以 bf16 乘进 x**：`scale` 是沿 k 的一维向量，乘到 x 的 `[BK,BP]` 行上后 cast bf16 送 Cube，省掉 `[BK,BP]` 的 fp32 临时量——这是让 `BK=256` 与 192KB UB 预算共存的关键（否则只能 BK=64，K 减半损失 ~30%）。
4. **2-head 打包（大工作集专用）**：把同 group 相邻 2 个 head 的行拼成 256B 宽（行宽 128B→256B），实测 x 读取带宽 684→1083 GB/s（+58%）；该路径只对 x 工作集大的形状开启（8192/16384 等），其余形状保持单 head 的 BK=256 路径，避免中工作集两次 k 迭代的损失。
5. **按形状 dispatch**：以 `C<nchunks>_H<nheads>_P<headdim>_G<ngroups>` 为 key 的精确表 + 泛化规则（`P>64 → HB=1`；`P≤64 → HB 取能整除 heads/group 的最大值 ≤16`；ratio 不整除自动退 1），覆盖隐藏集未见的形状。
6. **调度**：`grid = num_aicore × NC_MULT`，tile 按连续段或跨核跳跃分配（大 seqlen 用跳跃更均衡）；varlen、尾 chunk、非 2 幂 P/N、`chunk_size∈{8..256}` 全部 mask 覆盖。
7. 输出一次写回 fp32 `states`，无原子操作、无中间张量、无 Python 侧逐 chunk 循环。

## 3. 优化历程（官方评测器实测）

| 版本 | 结构 | case1 | case2 | avg |
| --- | --- | --- | --- | --- |
| v1 | 3D grid，per-head 重读 B，BP=BN=64/BK=32 | 32.46x | 34.68x | ~33x |
| v2 | persistent(20 核) + 双 head 合批复用 B | 89.50x | 109.23x | 99.36x |
| v4 | v2 + BK 64→128 | 126.82x | 176.98x | 151.90x |
| v6b | v4 + BK=256 自适应 + grid=2×num_aicore | 158.77x | 259.26x | 209.02x |
| **最终** | B 常驻 UB + 整 chunk 一次 dot + bf16 scale + 2-head 打包 + 并行度下限 dispatch + scale 侧选择 + 短K向量外积 + 精确key dispatch + **grid_eff 截断**（只启动 `ceil(T/ceil(T/grid))` 个程序） | **288.5x** | **485.71x** | **391.49x** |

## 3.5 形状 dispatch 表（隐藏集泛化的关键）

平台隐藏集是按 definition 的 axes 随机生成的，因此 dispatch 必须能泛化到没见过的形状。当前规则：

| 条件 | 结构 | 说明 |
|---|---|---|
| P ≤ 64、ratio = H/G 可被 HB 整除 | v8：单 head tile，B 常驻，BK=整 chunk | HB 取「能整除 ratio 的最大值 ≤16」，且保证 tiles ≥ 10（防小 shape 只有 1~8 个 tile 空转） |
| P > 64 | v8 但 HB=1 | M 维已被 P 撑满，合批只会减少 tile 数 |
| 命中 8 个实测赢家 key（h03/h04/h05/h09/h10/h11/h12/h15） | v13：2-head 拼 M，x 行宽 256B | 大工作集下 HBM burst 利用率 +58% |
| H=128 且 seqlen≥4096 且 P=64（覆盖未命中 key 的同类形状） | v13 | 3 次交替重复测量：4096/G=4 +12.1%（方差小）、8192/G=4 持平；门槛选 4096 以避开 2048 的 v8 反例（v8 快 20%） |
| 其余未命中形状 | v8 兜底 | 10 个随机形状探针验证：v8 在 H≤64 的形状上快 13~30%，兜底安全 |

> 为什么是「精确 key + 一条窄规则」而不是纯阈值：实测显示 v13/v8 的胜负翻转点取决于 (H, G, seqlen) 的组合（H=128 时 seq512 用 v13、seq2048 用 v8、G16/seq8192 又用 v13），纯阈值无法表达。因此保留精确 key，另加一条经 3 次重复验证的窄规则（H=128 且 seqlen≥4096 且 P=64），两者之外走 v8 兜底。

## 4. 性能数据（Ascend 910B4，官方评测器）

| workload | 本实现 latency | reference latency | speedup |
| --- | --- | --- | --- |
| chunkstate-001（seqlen=256, 1 chunk） | 0.015618 ms | 4.4073 ms | **282.18x** |
| chunkstate-002（seqlen=2048, 8 chunks） | 0.083036 ms | 35.2667 ms | **424.72x** |
| **平均** | 中位 0.044902 ms | — | **391.49x** |

官方评测：2/2 workloads PASSED（max_abs 7.91e-3 / 7.96e-3），Avg Speedup **391.49x**，Max **485.71x**。

扩展性（本地同口径，18 个隐藏形状含 varlen / 小 chunk / 非 2 幂 / ngroups=1）：**平均 219.99x → v83 折算 230.80x**（18 形状同进程逐形状 A/B：12 个受 grid 截断影响的形状 Δ 见下；v83 与 v53 在 18 形状上**逐位相同**，唯一差异是 launch 的 grid/NUM_CORES）；主验收 5 形状（256/2048/4096/8192/16384）平均 **307.4x**。

对比基线：官方 `definition.json` 中 `chunk_state_fwd_golden`（fp32 逐 chunk einsum）。题面要求 >1.2x，本实现远超门槛。

## 5. 精度验证

- 官方评测（npu-kernelbench）：2/2 workloads PASSED（atol=rtol=0.05，matched_ratio≥0.99），max_abs 5.8e-3~9.3e-3，anti_hack 干净。
- 本地同进程对拍：18 个隐藏形状 + 10 个随机形状（含 varlen、chunk_size 8~256、P=48/96/100、N=96、H=8~256、G=3）全部 PASS，err ≤ 9.3e-3（阈值 1e-2）。
- 大 shape 回归：seqlen=4096/8192/16384、headdim=128、ngroups=1、尾 chunk、varlen 全 PASS。

## 6. 复现

```bash
# 1) AtomGit Notebook（Ascend 910B），CANN 9.2.0-beta.2 + triton-ascend 3.6.0
# 2) 拉取公开评测集
git clone https://gitcode.com/linjianyong00111/Triton-1.git
# 3) 运行官方评测器
cd ascendc-kernelgen-data/npu-kernelbench
PYTHONPATH=src python3 -m npu_kernelbench.cli.main eval \
  "/path/to/Triton-1/公开案例题/Mamba-2 分块状态算子" \
  --solution solution.json --limit 2 --verbose
```

## 7. 文件

- `kernel.py`：算子实现，入口 `run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size)`，自包含（仅 torch/triton）。
- `README.md`：本文档。
- `solution.json`：官方评测器格式的打包（sources 与 kernel.py 逐字一致）。
- `assets.png`：官方评测器自测截图（2/2 PASSED）。
