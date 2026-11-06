# chunk_state_fwd（Mamba-2 SSD intra-chunk state 前向）— Triton-Ascend 实现

## 1. 算子语义

对每个 chunk $c$、head $h$、head 内第 $p$ 维、state 第 $n$ 维：

```
scale[h,c,k]  = exp(min(dA_cumsum[h,c,C-1] - dA_cumsum[h,c,k], 0)) * dt[h,c,k]
states[c,h,p,n] = Σ_{k<Lc} x[s_c+k, h, p] * scale[h,c,k] * B[s_c+k, g(h), n]
g(h) = h // (nheads / ngroups),  s_c = cu_chunk_seqlens[c],  Lc = s_{c+1} - s_c
```

* `dA_last` 取 **`chunk_size-1`** 位置（不是 `Lc-1`），与 vLLM `_chunk_state_fwd_kernel` /
  definition.json reference 一致；
* `min(..., 0)` 不能省：`dA_cumsum` 单调但 `dA_last - dA_cs[k] ≥ 0` 恒成立的写法只在
  `dA_last = dA_cs[Lc-1]` 时才对，这里参照的是 `chunk_size-1`，尾 chunk 时差值为负/正都可能出现；
* 输出固定 **fp32**（`states_in_fp32=True`）。

## 2. 接口

```python
states = run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size)
# B: [seqlen, ngroups, dstate] bf16
# x: [seqlen, nheads, headdim] bf16
# dt, dA_cumsum: [nheads, nchunks, chunk_size] fp32
# cu_chunk_seqlens: [nchunks+1] int32
# -> states: [nchunks, nheads, headdim, dstate] fp32
```

## 3. 设计思路

每个 program（AI Core）拿一段**连续**的 tile，tile = `(chunk c, group g, head-block hb, headdim 块 pp, dstate 块 nn)`。

**核心优化：按 group 复用 B。** 同一 group 内相邻 `HB` 个 head 共享同一张 `B[:, g, :]`，
把 `HB` 个 head 的 `headdim` 维拼进 GEMM 的 M 维（`M = HB × BLOCK_P`），一个 k 块只读一遍
`B`，`dot(xᵀ, b)` 一次算完 HB 个 head。`ngroups=8, nheads=128` 时 v1 的 B 流量有 16 倍冗余，
HB=2/4 后直接砍掉一半/四分之三。x 在同一 group 的相邻 head 上内存连续，拼接后的 tile
每行是 `HB×headdim` 个连续元素，DMA 也更友好。

其余：
* 沿 chunk 内 k 维按 `BLOCK_K` 分块，`tl.static_range` 静态展开（trip count = `chunk_size/BLOCK_K`），
  尾 chunk 用 `kk < Lc` 的 mask 跳过，不读越界 token；
* `scale` 在 fp32 里算好后**乘到 x**（x tile 宽度是 b 的一半，UB 里的 fp32 临时量省一半），
  再 cast 回 bf16 送 Cube；
* 累加器 `acc` 全程 fp32，最后一次 store 成 fp32 states。

## 4. 精度

与 definition.json 的 `chunk_state_fwd_golden` 对拍（fp32 einsum + Python 循环）。

<!-- 精度/性能数据表：待上机结果填充 -->

| 用例 | shape (seqlen,H,P,G,N,cs) | max_abs | 判定 |
| --- | --- | --- | --- |
| workload-001 | 256,128,64,8,128,256 | | |
| workload-002 | 2048,128,64,8,128,256 | | |

CPU 仿真（`test_local.py`，复刻 tiled 逻辑）：14/14 用例通过，max_abs ≤ 6.1e-3
（tolerance 0.05/0.05，评测器 max_error_cap 1e-2）。

## 5. 性能

<!-- 待填 -->

| 用例 | 本实现 | golden | speedup |
| --- | --- | --- | --- |
| workload-001 | | | |
| workload-002 | | | |

## 6. 复现

```bash
# 本机（CPU）逻辑对拍
python work/03_chunk_state_fwd/test_local.py
# 生成 solution.json
python work/03_chunk_state_fwd/gen_solution.py
# pod 上跑官方评测
bash /opt/atomgit/run_eval.sh eval "/opt/atomgit/Triton-1/公开案例题/Mamba-2 分块状态算子" \
    --solution /opt/atomgit/work/03/solution.json --limit 2 --verbose
```

## 7. 已知限制

* `chunk_size` 假定为 2 的幂（题面要求）；`Lc > chunk_size` 的非法输入按下标 clamp 处理；
* `ratio = nheads/ngroups` 不能被 HB 整除时自动退化成 HB=1；
* `headdim`/`dstate` 不整除 block 时走 mask 尾块。
