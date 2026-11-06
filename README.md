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

把 reference 里「逐 chunk × 逐 head 的数千次小 einsum」融合成**一次 kernel launch**，核心是消除 B 的重复搬运、把 k 维循环压到一次、并让核间调度隐藏访存延迟：

1. **同组双 head 合批，B 只搬一次**：同一 group 内相邻 2 个 head 共享同一块 `B`；一个 tile 内维护两份 `[BP,BN]` fp32 acc，`B` 读一次、供两次 `dot` 复用（`H/G=16` 时 B 重读减半；`H/G` 为奇数自动回退单 head）。
2. **BK 自适应到 256**：`BK = min(256, max(32, next_pow2(CS)))`。公开用例 `CS=256` 时一次 k 迭代覆盖整个 chunk，消掉第二次 k 循环与重复的 `dA/dt/exp` 读取（case2 197us→138us 的主增益）；隐藏小 chunk 用例自动降到 ≥32，不浪费 UB、不产生非法 dot K。
3. **persistent kernel，grid=2×AI Core 数**：910B4 实机 20 核 → grid=40；双倍 block 更好隐藏访存延迟（官方评测 +7x）。若评审环境核数不同，按 `num_aicore` 自动适配。
4. **scale 乘进 B**：`scale = exp(min(dA_last-dA,0))*dt` 是沿 k 的一维向量，乘到 `B` 的 `[BK,BN]` 行上后 cast bf16 送 Cube（`acc = tl.dot(tl.trans(x), bs, acc)`，fp32 累加）；避免 `[BP,BK]` 二维广播与 3D reshape——triton-ascend 3.6 的 `tl.reshape` 到 3D 会触发极慢代码生成（实测 v3 掉到 0.02x）。
5. **全 mask 泛化**：`p<P`、`n<N`、`k<Lc` 三重 mask + `other=0`，支持 varlen 尾块、`P/N` 非 2 幂、`chunk_size∈{8..256}`；GQA 用 `g = h // (H//G)`。
6. 输出一次写回 fp32 `states`，无原子操作、无中间张量、无 Python 侧逐 chunk 循环。

## 3. 优化历程（官方评测器实测）

| 版本 | 结构 | case1 | case2 | avg |
| --- | --- | --- | --- | --- |
| v1 | 3D grid，per-head 重读 B，BP=BN=64/BK=32 | 32.46x | 34.68x | ~33x |
| v2 | persistent(20 核) + 双 head 合批复用 B，BK=64/BN=128 | 89.50x | 109.23x | 99.36x |
| v3 | 拼 M 维一次 dot + 3D `tl.reshape` | 0.021x | 0.021x | 性能崩，放弃 |
| v4 | v2 仅 BK 64→128（不 reshape） | 126.82x | 176.98x | 151.90x |
| **v6b（最终）** | v4 + BK=256 自适应 + grid=2×num_aicore（40） | **158.77x** | **259.26x** | **209.02x** |

> 扫参结论：`BK 128→256` 是主增益；`BN=64` 掉到 83~123x（Cube 利用率低）；`HB=4` 因 4 份 fp32 acc 压 UB 略逊 `HB=2`；`NC=10` 掉到 ~130x。

## 4. 精度验证

- **官方评测（npu-kernelbench）**：2/2 workloads PASSED（`atol=rtol=0.05`，matched_ratio≥0.99），`max_abs` 5.76e-3 / 5.81e-3，`max_rel` 9.57e-2 / 9.43e-2，`anti_hack` 干净。
- **CPU 仿真对拍（40/40 PASS）**：纯 torch 复刻本实现 tiled 逻辑，与官方 reference 对拍，覆盖主验收 shape、varlen `[256,88,212,203]`、`chunk_size=8/16/32/128`、`P=100/N=96` 非 2 幂、`ngroups=1`、H=3 自动回退；全部 `match=1.0000`。
- **大 shape 回归 12 行全 PASS**：seqlen=4096/8192、headdim=128、ngroups=1、尾 chunk、varlen。

## 5. 性能数据（Ascend 910B4）

| workload | 本实现 latency | reference latency | speedup |
| --- | --- | --- | --- |
| chunkstate-001（seqlen=256, 1 chunk） | 0.028240 ms | 4.483739 ms | **158.77x** |
| chunkstate-002（seqlen=2048, 8 chunks） | 0.138599 ms | 35.9335 ms | **259.26x** |
| **平均** | 中位 0.083419 ms | — | **209.02x** |

大 shape 扩展性（自测）：seqlen=4096（16 chunks）347.0us / **209.3x**、seqlen=8192（32 chunks）710.2us / **202.2x**、ngroups=1 的 8192 75.7us / **220.2x**——8→32 chunks 近线性，长序列不掉速。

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
- `assets.png`：官方评测器自测截图（2/2 PASSED，avg 209.02x）。
