"""chunk_state_fwd — v82：grid 按 total_tiles 截断（只削空转程序；pair 与 res 两个启动点）

SCHED=0 时 `tpc = ceil(T/NC)`，`pid*tpc >= T` 的程序不处理任何 tile，但 v56 仍派发。
v82：在**各分支内、hb/hb_pair 定完之后**做 `G = max(1, min(grid, T))`，并让 **launch grid 与 NUM_CORES 实参
传同一个 G**（`NUM_CORES = G` ⇒ tpc=1 ⇒ pid p 处理 [p, p+1)），否则两者分叉会静默丢 tile。

  * 只对 **SCHED==0 且 T < grid** 生效；SCHED=1 与 T>=grid 一律逐字回退 v56；
  * `total_tiles` 实参原样传，`tpc` 仍在 device 侧算；
  * **fwd 启动点不动**（v56 原样）——本候选覆盖的 5 个形状只走 pair/res；
  * 开关 `_TUNE["GCLAMP"]`（默认 1）；0 = 逐字回退。

以下是 v56 原文：

chunk_state_fwd — v37：SCALE_SIDE（scale 移到 B 侧）

X_scaled^T @ B = X^T @ (diag(s) @ B)。B 常驻 UB 不变，按 head 生成 Bh = B * s[:,None]，
X 保持原始 bf16 直接进 dot —— scale 离开 X 的 load→trans 链。
代价：乘法量 [BK,BP] → [BK,BN]（P=N 相等；P=64/N=128 翻倍）。舍入位置改变，需验精度。
SCALE_SIDE=0 逐字等价于 v17。

--- 以下为 v17 / v13_dispatch 原文 ---


轮次 13 整包 A/B（18:00 出数）：v13 全量 189.57x vs 同批 s3 187.03x（+1.36%），
但 5 个形状 >5% 退化（h01/h02/h06/h08/h14），8 个形状 >5% 加速
（h03/h04/h05/h09/h10/h11/h12/h15）。赢输完全分离 → 按精确 shape key
只在这 8 个形状上打开 PATH=v13，其余 11 个形状逐字回退 s3 的 v8 路径。
本候选不改 v13 的 kernel 实现，只改 host 侧 dispatch（默认 PATH=v8 + 8 条 cfg）。

--- 以下为 v13 / s3 原文 ---

chunk_state_fwd — v13：2 head 拼 M 维 + B 常驻 UB + bf16 scale（基于 s3）

v13 = s3（hy4_combo_s3）+ deepseek 17:30 的 x 行宽探针结论：
  x 行宽 128B 的 strided 读 684GB/s，一次读同组 2 个 head（256B 行）1083GB/s。
落地：tile 改「2 head × [BK,128]」，一次 dot((128,BK),(BK,128))；
两个 head 的 decay*dt scale 用 tl.where 按列选（bf16 域，不做 3D reshape）；
B 整 chunk 常驻 UB 复用。仅当 headdim=BLOCK_P<=64、ratio 为偶数时启用，
其余形状逐字回退 s3 的 v8 路径。UB（BK=128）：
  b 2×[128,128]bf16 64KB + x [128,128]bf16 32KB + acc [128,128]fp32 64KB = 160KB。
BLOCK_K_PAIR 是 v13 路径独立的 BK 上限（默认 128；256 为 v13_k256 变体）。

--- 以下为 s3 / hy4_final 原文 ---

在 deepseek_bresuse 的 B 常驻结构上叠加 hy4 的调度/分块结论（2026-11-07 第一轮扫参）：

* 决定性组合：`PATH=v8` + `BLOCK_K=256`（host 取 min(256, next_pow2(cs))，
  即整 chunk 一次 dot、NKB=1）+ `SCALE_BF16=1`（去掉 [BK,BP] 的 fp32 临时量，解锁 UB）。
  实测 m1 288→441x、m5 152.6→259x、m4 260.5→391.5x。
* 泛化规则（覆盖平台隐藏形状，不只 5 个主形状）：
  P>64 → HB=1（M 维已 128，tile 数优先）；P<=64 → HB 取能整除 ratio 的最大值(≤16)
  （B 复用倍数优先）；ratio 不整除时自动退 1。
* 5 个主验收形状由 `_SHAPE_CFG` 精确表填实测最优，其余形状走泛化规则。
* 保留 NUM_STAGES 旋钮（Ascend 软件流水级数，0 = triton 默认 2），
  待 num_stages 实验出结论后可直接改默认值。

--- 以下为 v10/v12 原文 ---

结构完全沿用 `candidates/deepseek_bresuse/kernel.py`（v8 B 常驻 + v7 基线），
在其上叠加 hy4 的调度/分块旋钮，**不改变数据搬运语义**（scale 乘 x、fp32 acc、单次 store）：

1. 所有 constexpr 均可按 shape dispatch 或由扫参脚本 `set_config` 注入：
   PATH(v8/v7/auto)、HB、BLOCK_P/N/K、NC_MULT、SCHED、EXP2、SCALE_BF16、MIN_TILES。
2. v8 / v7 都支持两种 tile 调度：SCHED=0 连续段（相邻 tile 共享 (c,g) → B 命中 L2），
   SCHED=1 跨核跳跃（tile 数不是 grid 整数倍时更均衡）；grid = num_aicore * NC_MULT。
3. **v8 对 headdim>64 开放**（PATH="v8"）：m5(P=128) 也能吃 B 常驻，是本次重点实验。
4. EXP2：exp → exp2(x*log2e)；SCALE_BF16：scale 在 bf16 里乘，省掉 [BK,BP] 的 fp32
   临时量，用来解锁 BK=256（一次 k 迭代覆盖整 chunk）与 v8 在大 BLOCK_P 下的 UB 预算。
5. 默认配置（PATH=auto）逐位复现 deepseek_bresuse 的 dispatch。

入口：run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size) -> states fp32
"""

import torch
import triton
import triton.language as tl

_NUM_CORES = None

# ---- 调参旋钮（正式值 = deepseek_bresuse 的 dispatch 行为） ----
_TUNE = dict(
    PATH="v8",         # 默认逐字回退 s3；仅 _SHAPE_CFG 里 8 个赢家 key 打开 v13
    HB=0,              # 0 = 泛化规则：P>64→1；否则取能整除 ratio 的最大值(≤16)
    BLOCK_P=128,       # 上限，实际取 min(., next_pow2(headdim))
    BLOCK_N=128,       # 上限，实际取 min(., next_pow2(dstate))
    BLOCK_K=256,       # 上限，实际取 min(., next_pow2(cs)) → 整 chunk 一次 dot（回退 v8 用）
    BLOCK_K_PAIR=128,  # v13 专用：双 head 路径的 BK 上限（UB 160KB 预算）
    NC_MULT=1,         # grid = num_aicore * NC_MULT
    SCHED=0,           # 0 连续段 / 1 跨核跳跃
    EXP2=0,            # 1: exp2(x*log2e) 代替 exp(x)
    SCALE_BF16=1,
    EXPSKIP=1,       # v108：A[h]>=0 的 head 上 exp 恒等 ⇒ 跳过（逐位相同）
    BHOISTP=1,       # v95res3-fix：B 跨 per_group 段外提（仅 h18/h07 生效）
    MIN_TILES=160,     # 保留兼容（新 HB 规则不再用它）
    NUM_STAGES=0,      # 0 = 用 triton-ascend 默认(2)；>0 传 num_stages=<n> 开多级流水
    SCALE_SIDE=0,      # v37：0 = scale 在 X 侧（v17），1 = 移到 B 侧
    VEC_H15=1,         # 1=h15 精确形状启用 Vector 外积路径；0=逐字回退 v41
    GCLAMP=1,          # v83：SCHED=0 时 grid_eff=ceil(T/ceil(T/grid))，NUM_CORES 实参同步
)

# ---- 主验收 5 形状：逐 shape 实测最优（sweep_v10，profile_kernel 同口径） ----
_SHAPE_CFG = {
    # m1 441.0x (79.4us)：P=64，HB=8 在 B 复用与 tile 均衡间最优
    "C8_H128_P64_G8": dict(HB=8, BLOCK_K=256, SCALE_BF16=1),   # v46.1: family 回退 v41，避免未测 N/cs 泛化
    "C8_H128_P64_G8_N128_CS256": dict(HB=16, BLOCK_K=256, SCALE_BF16=1, PATH="v13"),  # v46.1: h02 exact key
    # m2 218.6x (323.4us)：大 seqlen 工作集超 L2，BK=256 收益小，取最大 HB
    "C16_H128_P64_G8": dict(HB=16, BLOCK_K=256, SCALE_BF16=1),
    # m3 199.7x (697.1us)：同上，HB=4 略优于 16（差异在噪声级）
    "C32_H128_P64_G8": dict(BLOCK_K=256, SCALE_BF16=1),   # v14: 去掉 HB=4（pair 路径用 pick_hb=16，B 复用 4x）
    # m4 391.5x (41.2us)：G=1 只有一个 group，大 HB 让 B 只读一次，NC=2 再补并行度
    "C32_H16_P64_G1": dict(HB=16, BLOCK_K=256, SCALE_BF16=1, NC_MULT=2),
    # m5 259.0x (36.2us)：P=128，M 维已吃满，HB=1 保 tile 数
    "C8_H32_P128_G8": dict(HB=1, BLOCK_K=256, SCALE_BF16=1),
    # [组合 s1] h08_hb1: 仅 h08_768_tail 命中 — tiles 24→48，牺牲 B 复用换并行度
    "C3_H16_P64_G8_N128_CS256": dict(HB=1),
    # [组合 s2] h14_hb1: 仅 h14_varlen 命中 — tiles 32→64
    "C4_H16_P64_G8_N128_CS256": dict(HB=1),
    # [组合 s3] h11_hb4: 仅 h11_cs8_64 命中；轮次 13 A/B 里 v13 再 +6.5%
    "C8_H8_P64_G1_N128_CS8": dict(HB=1, PATH="v13"),   # v53: h11 HB4→1（9.31→8.62us, -7.4%）
    # ---- [轮次 13d] 18:00 同进程 A/B 中 v13 >5% 加速的 8 个形状 ----
    "C16_H128_P64_G8_N128_CS256": dict(PATH="v13"),   # h03 +17.2%
    "C32_H128_P64_G8_N128_CS256": dict(PATH="v13"),   # h04 +7.8%
    "C64_H128_P64_G8_N128_CS256": dict(PATH="v13"),   # h05 +37.0%
    "C4_H16_P32_G4_N64_CS32": dict(PATH="v13"),       # h09 +8.6%
    "C7_H16_P32_G4_N64_CS16": dict(PATH="v13"),       # h10 +12.5%
    "C4_H32_P64_G8_N128_CS128": dict(PATH="v13", HB=1),   # v53: h12 HB4→1（14.6→12.3us, -15.8%）     # h12 +6.4%
    "C8_H16_P32_G4_N64_CS8": dict(PATH="v13"),        # h15 +7.4%
}
_OVERRIDE = None


def set_config(**kw):
    """扫参用：覆盖全局配置；set_config() 无参则恢复内置 shape dispatch。"""
    global _OVERRIDE
    _OVERRIDE = dict(kw) if kw else None


def set_shape_cfg(d):
    """扫参用：替换 shape dispatch 表。"""
    global _SHAPE_CFG
    _SHAPE_CFG = dict(d)


def _num_cores():
    """AI Core 数（缓存）。"""
    global _NUM_CORES
    if _NUM_CORES is None:
        try:
            import triton.runtime.driver as driver

            dev = torch.npu.current_device()
            _NUM_CORES = int(driver.active.utils.get_device_properties(dev)["num_aicore"])
        except Exception:
            _NUM_CORES = 40
    return _NUM_CORES


@triton.jit
def _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim, col, pmask,
                x_stride_s, dA_last,
                EXP2: tl.constexpr, SCALE_BF16: tl.constexpr):
    """v8 用：取一个 k 块的 x，乘上 decay*dt，返回转置后的 [BP, BK]（dot 左矩阵）。"""
    da_k = tl.load(da_ptr + drow + kk, mask=km, other=0.0)
    dt_k = tl.load(dt_ptr + drow + kk, mask=km, other=0.0)
    decay = tl.minimum(dA_last - da_k, 0.0)
    if EXP2:
        sc = tl.exp2(decay * 1.4426950408889634) * dt_k
    else:
        sc = tl.exp(decay) * dt_k
    xv = tl.load(x_ptr + (s + kk)[:, None] * x_stride_s + h * headdim + col[None, :],
                 mask=km[:, None] & pmask[None, :], other=0.0)
    if SCALE_BF16:
        xs = (xv.to(tl.bfloat16) * sc.to(tl.bfloat16)[:, None]).to(tl.bfloat16)
    else:
        xs = (xv.to(tl.float32) * sc[:, None]).to(tl.bfloat16)
    return tl.trans(xs)


@triton.jit
def _raw_pair(x_ptr, b_blk, da_ptr, dt_ptr, drow, kk, km, s, h, headdim, col,
              pmask, x_stride_s, dA_last,
              EXP2: tl.constexpr, SCALE_BF16: tl.constexpr):
    """B 侧 scale：X 原样转置进 dot，decay*dt 乘到当前 head 的 B 副本上。"""
    da_k = tl.load(da_ptr + drow + kk, mask=km, other=0.0)
    dt_k = tl.load(dt_ptr + drow + kk, mask=km, other=0.0)
    decay = tl.minimum(dA_last - da_k, 0.0)
    if EXP2:
        sc = tl.exp2(decay * 1.4426950408889634) * dt_k
    else:
        sc = tl.exp(decay) * dt_k
    xv = tl.load(x_ptr + (s + kk)[:, None] * x_stride_s + h * headdim + col[None, :],
                 mask=km[:, None] & pmask[None, :], other=0.0)
    a = tl.trans(xv.to(tl.bfloat16))
    if SCALE_BF16:
        bh = (b_blk * sc.to(tl.bfloat16)[:, None]).to(tl.bfloat16)
    else:
        bh = (b_blk.to(tl.float32) * sc[:, None]).to(tl.bfloat16)
    return a, bh


@triton.jit
def _res_tile(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    t, per_chunk, per_group, n_pn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, NKB: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, SCALE_SIDE: tl.constexpr,
):
    """v8 的单个 tile：(chunk, group, head-block, p-block, n-block)，整个 chunk 的 B 常驻 UB。"""
    offs_k = tl.arange(0, BLOCK_K)
    offs_p = tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, BLOCK_N)
    stride_head = headdim * dstate

    c = t // per_chunk
    r0 = t % per_chunk
    g = r0 // per_group
    r1 = r0 % per_group
    hb = r1 // n_pn
    r2 = r1 % n_pn
    pp = r2 // num_n
    nn = r2 % num_n

    s = tl.load(cu_ptr + c)
    e = tl.load(cu_ptr + c + 1)
    lc = e - s
    h0 = g * ratio + hb * HB

    col = pp * BLOCK_P + offs_p            # 仿射列偏移
    pmask = col < headdim
    n = nn * BLOCK_N + offs_n
    nmask = n < dstate

    # ---- 整个 chunk 的 B 一次加载、常驻 UB ----
    boff = g * dstate + n[None, :]
    k0 = offs_k
    b0 = tl.load(b_ptr + (s + k0)[:, None] * b_stride_s + boff,
                 mask=(k0 < lc)[:, None] & nmask[None, :], other=0.0)
    if NKB > 1:
        k1 = BLOCK_K + offs_k
        b1 = tl.load(b_ptr + (s + k1)[:, None] * b_stride_s + boff,
                     mask=(k1 < lc)[:, None] & nmask[None, :], other=0.0)
    if NKB > 2:
        k2 = 2 * BLOCK_K + offs_k
        b2 = tl.load(b_ptr + (s + k2)[:, None] * b_stride_s + boff,
                     mask=(k2 < lc)[:, None] & nmask[None, :], other=0.0)
        k3 = 3 * BLOCK_K + offs_k
        b3 = tl.load(b_ptr + (s + k3)[:, None] * b_stride_s + boff,
                     mask=(k3 < lc)[:, None] & nmask[None, :], other=0.0)

    crow = c * chunk_size
    for hh in range(0, HB):
        h = h0 + hh
        drow = h * dt_head_stride + crow
        dA_last = tl.load(da_ptr + drow + (chunk_size - 1))

        kk = k0
        km = kk < lc
        if SCALE_SIDE == 1:
            a0, bh0 = _raw_pair(x_ptr, b0, da_ptr, dt_ptr, drow, kk, km, s, h,
                                headdim, col, pmask, x_stride_s, dA_last,
                                EXP2, SCALE_BF16)
            acc = tl.dot(a0, bh0, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.float32))
        else:
            a0 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a0, b0, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.float32))
        if NKB > 1:
            kk = k1
            km = kk < lc
            a1 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a1, b1, acc)
        if NKB > 2:
            kk = k2
            km = kk < lc
            a2 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a2, b2, acc)
            kk = k3
            km = kk < lc
            a3 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a3, b3, acc)

        so = (c * nheads + h) * stride_head + col[:, None] * dstate + n[None, :]
        tl.store(out_ptr + so, acc, mask=pmask[:, None] & nmask[None, :])


@triton.jit
def _res_tile_p(
    x_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    t, per_chunk, per_group, n_pn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, dt_head_stride,
    b0, b1, b2, b3,
    HB: tl.constexpr, NKB: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, SCALE_SIDE: tl.constexpr,
):
    """v8 的单个 tile：(chunk, group, head-block, p-block, n-block)，整个 chunk 的 B 常驻 UB。"""
    offs_k = tl.arange(0, BLOCK_K)
    offs_p = tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, BLOCK_N)
    stride_head = headdim * dstate

    c = t // per_chunk
    r0 = t % per_chunk
    g = r0 // per_group
    r1 = r0 % per_group
    hb = r1 // n_pn
    r2 = r1 % n_pn
    pp = r2 // num_n
    nn = r2 % num_n

    s = tl.load(cu_ptr + c)
    e = tl.load(cu_ptr + c + 1)
    lc = e - s
    h0 = g * ratio + hb * HB

    col = pp * BLOCK_P + offs_p            # 仿射列偏移
    pmask = col < headdim
    n = nn * BLOCK_N + offs_n
    nmask = n < dstate

    # ---- 整个 chunk 的 B 一次加载、常驻 UB ----
    k0 = offs_k
    if NKB > 1:
        k1 = BLOCK_K + offs_k
    if NKB > 2:
        k2 = 2 * BLOCK_K + offs_k
        k3 = 3 * BLOCK_K + offs_k

    crow = c * chunk_size
    for hh in range(0, HB):
        h = h0 + hh
        drow = h * dt_head_stride + crow
        dA_last = tl.load(da_ptr + drow + (chunk_size - 1))

        kk = k0
        km = kk < lc
        if SCALE_SIDE == 1:
            a0, bh0 = _raw_pair(x_ptr, b0, da_ptr, dt_ptr, drow, kk, km, s, h,
                                headdim, col, pmask, x_stride_s, dA_last,
                                EXP2, SCALE_BF16)
            acc = tl.dot(a0, bh0, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.float32))
        else:
            a0 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a0, b0, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.float32))
        if NKB > 1:
            kk = k1
            km = kk < lc
            a1 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a1, b1, acc)
        if NKB > 2:
            kk = k2
            km = kk < lc
            a2 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a2, b2, acc)
            kk = k3
            km = kk < lc
            a3 = _scaled_x_t(x_ptr, da_ptr, dt_ptr, drow, kk, km, s, h, headdim,
                             col, pmask, x_stride_s, dA_last, EXP2, SCALE_BF16)
            acc = tl.dot(a3, b3, acc)

        so = (c * nheads + h) * stride_head + col[:, None] * dstate + n[None, :]
        tl.store(out_ptr + so, acc, mask=pmask[:, None] & nmask[None, :])


@triton.jit
def _chunk_state_res_kernel_bp(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    total_tiles, per_chunk, per_group, n_pn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, NKB: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_CORES: tl.constexpr, SCHED: tl.constexpr,
    EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, SCALE_SIDE: tl.constexpr,
    BHOISTP: tl.constexpr,
):
    """v95pure：仅把 B 的载入按 (c,g) 段外提；tile 体与 _res_tile 逐字相同。"""
    pid = tl.program_id(0)
    tpc = (total_tiles + NUM_CORES - 1) // NUM_CORES
    t_start = pid * tpc
    t_end = tl.minimum(t_start + tpc, total_tiles)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    seg_lo = t_start // per_group
    seg_hi = (t_end + per_group - 1) // per_group
    for seg in range(seg_lo, seg_hi):
        t_seg0 = seg * per_group
        c = t_seg0 // per_chunk
        r0 = t_seg0 % per_chunk
        g = r0 // per_group
        s = tl.load(cu_ptr + c)
        e = tl.load(cu_ptr + c + 1)
        lc = e - s
        n = offs_n
        nmask = n < dstate
        boff = g * dstate + n[None, :]
        k0 = offs_k
        b0 = tl.load(b_ptr + (s + k0)[:, None] * b_stride_s + boff,
                     mask=(k0 < lc)[:, None] & nmask[None, :], other=0.0)
        b1 = b0
        b2 = b0
        b3 = b0
        if NKB > 1:
            k1 = BLOCK_K + offs_k
            b1 = tl.load(b_ptr + (s + k1)[:, None] * b_stride_s + boff,
                         mask=(k1 < lc)[:, None] & nmask[None, :], other=0.0)
        if NKB > 2:
            k2 = 2 * BLOCK_K + offs_k
            b2 = tl.load(b_ptr + (s + k2)[:, None] * b_stride_s + boff,
                         mask=(k2 < lc)[:, None] & nmask[None, :], other=0.0)
            k3 = 3 * BLOCK_K + offs_k
            b3 = tl.load(b_ptr + (s + k3)[:, None] * b_stride_s + boff,
                         mask=(k3 < lc)[:, None] & nmask[None, :], other=0.0)
        t_lo = tl.maximum(t_start, t_seg0)
        t_hi = tl.minimum(t_end, t_seg0 + per_group)
        for t in range(t_lo, t_hi):
            _res_tile_p(x_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
                        t, per_chunk, per_group, n_pn, num_n,
                        chunk_size, nheads, ratio, headdim, dstate,
                        x_stride_s, dt_head_stride,
                        b0, b1, b2, b3,
                        HB, NKB, BLOCK_P, BLOCK_N, BLOCK_K,
                        EXP2, SCALE_BF16, SCALE_SIDE)

@triton.jit
def _chunk_state_res_kernel(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    total_tiles, per_chunk, per_group, n_pn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, NKB: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_CORES: tl.constexpr, SCHED: tl.constexpr,
    EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, SCALE_SIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if SCHED == 0:
        tpc = (total_tiles + NUM_CORES - 1) // NUM_CORES
        t_end = tl.minimum(pid * tpc + tpc, total_tiles)
        for t in range(pid * tpc, t_end):
            _res_tile(x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
                      t, per_chunk, per_group, n_pn, num_n,
                      chunk_size, nheads, ratio, headdim, dstate,
                      x_stride_s, b_stride_s, dt_head_stride,
                      HB, NKB, BLOCK_P, BLOCK_N, BLOCK_K, EXP2, SCALE_BF16,
                      SCALE_SIDE)
    else:
        for t in range(pid, total_tiles, NUM_CORES):
            _res_tile(x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
                      t, per_chunk, per_group, n_pn, num_n,
                      chunk_size, nheads, ratio, headdim, dstate,
                      x_stride_s, b_stride_s, dt_head_stride,
                      HB, NKB, BLOCK_P, BLOCK_N, BLOCK_K, EXP2, SCALE_BF16,
                      SCALE_SIDE)


@triton.jit
def _pair_k(x_ptr, da_ptr, dt_ptr, s, kk, km, h, headdim, col, pmask,
            x_stride_s, drow0, drow1, dA_last0, dA_last1, sel, b_blk, acc,
            EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, EXPSKIP: tl.constexpr):
    """v13 的一个 k 块：一次读 2 个 head 的 x（256B 行），dot 出 [2*BP,BN] 累加。

    v108(EXPSKIP)：A[h]>=0 的 head 上 dA_last-dA_cs >= 0 恒成立（sign 沿 k 不变）
    ⇒ exp(min(decay,0)) = exp(0) = 1.0 精确 ⇒ scale = dt，**逐位相同**。
    判符号只需一次标量 load：dA_cumsum[h,c,0] = dt[h,c,0]*A[h]，dt>0。
    """
    da0 = tl.load(da_ptr + drow0 + kk, mask=km, other=0.0)
    da1 = tl.load(da_ptr + drow1 + kk, mask=km, other=0.0)
    dt0 = tl.load(dt_ptr + drow0 + kk, mask=km, other=0.0)
    dt1 = tl.load(dt_ptr + drow1 + kk, mask=km, other=0.0)
    if EXPSKIP:
        p0 = tl.load(da_ptr + drow0) >= 0.0
        p1 = tl.load(da_ptr + drow1) >= 0.0
        if EXP2:
            if p0:
                sc0 = dt0
            else:
                sc0 = tl.exp2(tl.minimum(dA_last0 - da0, 0.0) * 1.4426950408889634) * dt0
            if p1:
                sc1 = dt1
            else:
                sc1 = tl.exp2(tl.minimum(dA_last1 - da1, 0.0) * 1.4426950408889634) * dt1
        else:
            if p0:
                sc0 = dt0
            else:
                sc0 = tl.exp(tl.minimum(dA_last0 - da0, 0.0)) * dt0
            if p1:
                sc1 = dt1
            else:
                sc1 = tl.exp(tl.minimum(dA_last1 - da1, 0.0)) * dt1
    else:
        if EXP2:
            sc0 = tl.exp2(tl.minimum(dA_last0 - da0, 0.0) * 1.4426950408889634) * dt0
            sc1 = tl.exp2(tl.minimum(dA_last1 - da1, 0.0) * 1.4426950408889634) * dt1
        else:
            sc0 = tl.exp(tl.minimum(dA_last0 - da0, 0.0)) * dt0
            sc1 = tl.exp(tl.minimum(dA_last1 - da1, 0.0)) * dt1
    xv = tl.load(x_ptr + (s + kk)[:, None] * x_stride_s + h * headdim + col[None, :],
                 mask=km[:, None] & pmask[None, :], other=0.0)
    if SCALE_BF16:
        # where 直接在 bf16 域做，避免 [BK,2BP] 的 fp32 临时量（UB 160KB 预算的关键）
        xs = (xv.to(tl.bfloat16) * tl.where(
            sel, sc0.to(tl.bfloat16)[:, None], sc1.to(tl.bfloat16)[:, None])
        ).to(tl.bfloat16)
    else:
        xs = (xv.to(tl.float32) * tl.where(
            sel, sc0[:, None], sc1[:, None])).to(tl.bfloat16)
    return tl.dot(tl.trans(xs), b_blk, acc)


@triton.jit
def _pair_tile(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    t, per_chunk, per_group, n_pn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, NKB: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, EXPSKIP: tl.constexpr,
):
    """v13 tile：2 个 head 拼 M 维（MB=2*BLOCK_P），x 一次读 256B 行，B 常驻 UB。

    与 s3 的 _res_tile 数学等价：tile 内顺序处理 HB(偶数) 个 head，每 2 个 head
    合成一次 dot；两 head 的 scale 用 tl.where 按列选，不做 3D reshape。
    """
    MB: tl.constexpr = 2 * BLOCK_P
    offs_k = tl.arange(0, BLOCK_K)
    offs_m = tl.arange(0, MB)
    offs_n = tl.arange(0, BLOCK_N)
    stride_head = headdim * dstate

    c = t // per_chunk
    r0 = t % per_chunk
    g = r0 // per_group
    r1 = r0 % per_group
    hb = r1 // n_pn
    r2 = r1 % n_pn
    pp = r2 // num_n
    nn = r2 % num_n

    s = tl.load(cu_ptr + c)
    e = tl.load(cu_ptr + c + 1)
    lc = e - s
    h0 = g * ratio + hb * HB

    col = pp * BLOCK_P + offs_m            # 仿射列偏移，连续覆盖 head h / h+1
    pmask = col < 2 * headdim
    n = nn * BLOCK_N + offs_n
    nmask = n < dstate

    # ---- 整个 chunk 的 B 一次加载、常驻 UB（与 s3 逐字相同） ----
    boff = g * dstate + n[None, :]
    k0 = offs_k
    b0 = tl.load(b_ptr + (s + k0)[:, None] * b_stride_s + boff,
                 mask=(k0 < lc)[:, None] & nmask[None, :], other=0.0)
    if NKB > 1:
        k1 = BLOCK_K + offs_k
        b1 = tl.load(b_ptr + (s + k1)[:, None] * b_stride_s + boff,
                     mask=(k1 < lc)[:, None] & nmask[None, :], other=0.0)
    if NKB > 2:
        k2 = 2 * BLOCK_K + offs_k
        b2 = tl.load(b_ptr + (s + k2)[:, None] * b_stride_s + boff,
                     mask=(k2 < lc)[:, None] & nmask[None, :], other=0.0)
        k3 = 3 * BLOCK_K + offs_k
        b3 = tl.load(b_ptr + (s + k3)[:, None] * b_stride_s + boff,
                     mask=(k3 < lc)[:, None] & nmask[None, :], other=0.0)

    crow = c * chunk_size
    sel = (offs_m < BLOCK_P)[None, :]
    for hp in range(0, HB // 2):
        h = h0 + 2 * hp
        drow0 = h * dt_head_stride + crow
        drow1 = (h + 1) * dt_head_stride + crow
        dA_last0 = tl.load(da_ptr + drow0 + (chunk_size - 1))
        dA_last1 = tl.load(da_ptr + drow1 + (chunk_size - 1))

        acc = tl.zeros([MB, BLOCK_N], dtype=tl.float32)
        acc = _pair_k(x_ptr, da_ptr, dt_ptr, s, k0, k0 < lc, h, headdim,
                      col, pmask, x_stride_s, drow0, drow1, dA_last0, dA_last1,
                      sel, b0, acc, EXP2, SCALE_BF16, EXPSKIP)
        if NKB > 1:
            acc = _pair_k(x_ptr, da_ptr, dt_ptr, s, k1, k1 < lc, h, headdim,
                          col, pmask, x_stride_s, drow0, drow1, dA_last0, dA_last1,
                          sel, b1, acc, EXP2, SCALE_BF16, EXPSKIP)
        if NKB > 2:
            acc = _pair_k(x_ptr, da_ptr, dt_ptr, s, k2, k2 < lc, h, headdim,
                          col, pmask, x_stride_s, drow0, drow1, dA_last0, dA_last1,
                          sel, b2, acc, EXP2, SCALE_BF16, EXPSKIP)
            acc = _pair_k(x_ptr, da_ptr, dt_ptr, s, k3, k3 < lc, h, headdim,
                          col, pmask, x_stride_s, drow0, drow1, dA_last0, dA_last1,
                          sel, b3, acc, EXP2, SCALE_BF16, EXPSKIP)

        # states 中相邻 head 连续：col 线性跨 2*headdim，一次 store 覆盖两个 head
        so = (c * nheads + h) * stride_head + col[:, None] * dstate + n[None, :]
        tl.store(out_ptr + so, acc, mask=pmask[:, None] & nmask[None, :])


@triton.jit
def _chunk_state_pair_kernel(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    total_tiles, per_chunk, per_group, n_pn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, NKB: tl.constexpr,
    BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_CORES: tl.constexpr, SCHED: tl.constexpr,
    EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, EXPSKIP: tl.constexpr,
):
    pid = tl.program_id(0)
    if SCHED == 0:
        tpc = (total_tiles + NUM_CORES - 1) // NUM_CORES
        t_end = tl.minimum(pid * tpc + tpc, total_tiles)
        for t in range(pid * tpc, t_end):
            _pair_tile(x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
                       t, per_chunk, per_group, n_pn, num_n,
                       chunk_size, nheads, ratio, headdim, dstate,
                       x_stride_s, b_stride_s, dt_head_stride,
                       HB, NKB, BLOCK_P, BLOCK_N, BLOCK_K, EXP2, SCALE_BF16, EXPSKIP)
    else:
        for t in range(pid, total_tiles, NUM_CORES):
            _pair_tile(x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
                       t, per_chunk, per_group, n_pn, num_n,
                       chunk_size, nheads, ratio, headdim, dstate,
                       x_stride_s, b_stride_s, dt_head_stride,
                       HB, NKB, BLOCK_P, BLOCK_N, BLOCK_K, EXP2, SCALE_BF16, EXPSKIP)


@triton.jit
def _fwd_tile(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    t, per_chunk, per_group, per_headn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, EXP2: tl.constexpr, SCALE_BF16: tl.constexpr,
):
    """v7 的单个 tile：HB 个 head 拼进 M 维，每轮 k 读一次 B。"""
    MB: tl.constexpr = HB * BLOCK_P
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, MB)
    stride_head = headdim * dstate

    c = t // per_chunk
    r0 = t % per_chunk
    g = r0 // per_group
    r1 = r0 % per_group
    hb = r1 // per_headn
    r2 = r1 % per_headn
    pp = r2 // num_n
    nn = r2 % num_n

    s = tl.load(cu_ptr + c)
    e = tl.load(cu_ptr + c + 1)
    lc = e - s
    h0 = g * ratio + hb * HB

    col = pp * BLOCK_P + offs_r            # 仿射：x 平面内的线性列偏移
    pmask = col < (headdim * HB)
    n = nn * BLOCK_N + offs_n
    nmask = n < dstate
    smask = pmask[:, None] & nmask[None, :]

    krow0 = c * chunk_size
    dA_last0 = tl.load(da_ptr + h0 * dt_head_stride + krow0 + (chunk_size - 1))
    if HB > 1:
        dA_last1 = tl.load(da_ptr + (h0 + 1) * dt_head_stride + krow0 + (chunk_size - 1))
    if HB > 2:
        dA_last2 = tl.load(da_ptr + (h0 + 2) * dt_head_stride + krow0 + (chunk_size - 1))
        dA_last3 = tl.load(da_ptr + (h0 + 3) * dt_head_stride + krow0 + (chunk_size - 1))
    sel1 = (offs_r < BLOCK_P)[None, :]
    sel2 = (offs_r < 2 * BLOCK_P)[None, :]
    sel3 = (offs_r < 3 * BLOCK_P)[None, :]

    acc = tl.zeros([MB, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, lc, BLOCK_K):
        kk = k0 + offs_k
        kmask = kk < lc

        bo = (s + kk)[:, None] * b_stride_s + g * dstate + n[None, :]
        bv = tl.load(b_ptr + bo, mask=kmask[:, None] & nmask[None, :], other=0.0)

        xo = (s + kk)[:, None] * x_stride_s + h0 * headdim + col[None, :]
        xv = tl.load(x_ptr + xo, mask=kmask[:, None] & pmask[None, :], other=0.0)

        krow = krow0 + kk
        if EXP2:
            sc0 = tl.exp2(tl.minimum(
                dA_last0 - tl.load(da_ptr + h0 * dt_head_stride + krow, mask=kmask, other=0.0),
                0.0) * 1.4426950408889634) * tl.load(
                    dt_ptr + h0 * dt_head_stride + krow, mask=kmask, other=0.0)
        else:
            sc0 = tl.exp(tl.minimum(
                dA_last0 - tl.load(da_ptr + h0 * dt_head_stride + krow, mask=kmask, other=0.0),
                0.0)) * tl.load(dt_ptr + h0 * dt_head_stride + krow, mask=kmask, other=0.0)
        if HB > 1:
            if EXP2:
                sc1 = tl.exp2(tl.minimum(
                    dA_last1 - tl.load(da_ptr + (h0 + 1) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0) * 1.4426950408889634) * tl.load(
                        dt_ptr + (h0 + 1) * dt_head_stride + krow, mask=kmask, other=0.0)
            else:
                sc1 = tl.exp(tl.minimum(
                    dA_last1 - tl.load(da_ptr + (h0 + 1) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0)) * tl.load(
                        dt_ptr + (h0 + 1) * dt_head_stride + krow, mask=kmask, other=0.0)
            scm = tl.where(sel1, sc0[:, None], sc1[:, None])
        else:
            scm = sc0[:, None]
        if HB > 2:
            if EXP2:
                sc2 = tl.exp2(tl.minimum(
                    dA_last2 - tl.load(da_ptr + (h0 + 2) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0) * 1.4426950408889634) * tl.load(
                        dt_ptr + (h0 + 2) * dt_head_stride + krow, mask=kmask, other=0.0)
                sc3 = tl.exp2(tl.minimum(
                    dA_last3 - tl.load(da_ptr + (h0 + 3) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0) * 1.4426950408889634) * tl.load(
                        dt_ptr + (h0 + 3) * dt_head_stride + krow, mask=kmask, other=0.0)
            else:
                sc2 = tl.exp(tl.minimum(
                    dA_last2 - tl.load(da_ptr + (h0 + 2) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0)) * tl.load(
                        dt_ptr + (h0 + 2) * dt_head_stride + krow, mask=kmask, other=0.0)
                sc3 = tl.exp(tl.minimum(
                    dA_last3 - tl.load(da_ptr + (h0 + 3) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0)) * tl.load(
                        dt_ptr + (h0 + 3) * dt_head_stride + krow, mask=kmask, other=0.0)
            scm = tl.where(sel3, tl.where(sel2, scm, sc2[:, None]), sc3[:, None])
        if SCALE_BF16:
            xs = (xv.to(tl.bfloat16) * scm.to(tl.bfloat16)).to(tl.bfloat16)
        else:
            xs = (xv.to(tl.float32) * scm).to(tl.bfloat16)
        acc = tl.dot(tl.trans(xs), bv, acc)

    so = (c * nheads + h0) * stride_head + col[:, None] * dstate + n[None, :]
    tl.store(out_ptr + so, acc, mask=smask)


@triton.jit
def _chunk_state_fwd_kernel(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    total_tiles, per_chunk, per_group, per_headn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, NUM_CORES: tl.constexpr, SCHED: tl.constexpr,
    EXP2: tl.constexpr, SCALE_BF16: tl.constexpr, EXPSKIP: tl.constexpr,
):
    pid = tl.program_id(0)
    if SCHED == 0:
        tpc = (total_tiles + NUM_CORES - 1) // NUM_CORES
        t_begin = pid * tpc
        t_end = tl.minimum(t_begin + tpc, total_tiles)
        for t in range(t_begin, t_end):
            _fwd_tile(x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
                      t, per_chunk, per_group, per_headn, num_n,
                      chunk_size, nheads, ratio, headdim, dstate,
                      x_stride_s, b_stride_s, dt_head_stride,
                      HB, BLOCK_P, BLOCK_N, BLOCK_K, EXP2, SCALE_BF16)
    else:
        for t in range(pid, total_tiles, NUM_CORES):
            _fwd_tile(x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
                      t, per_chunk, per_group, per_headn, num_n,
                      chunk_size, nheads, ratio, headdim, dstate,
                      x_stride_s, b_stride_s, dt_head_stride,
                      HB, BLOCK_P, BLOCK_N, BLOCK_K, EXP2, SCALE_BF16)


@triton.jit
def _vec_h15_kernel(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    C, H, P, GROUPS, N, CS,
    x_stride_s, b_stride_s, dt_head_stride,
    TILES_P: tl.constexpr, TILES_N: tl.constexpr,
    BP_TILE: tl.constexpr, BN_TILE: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_h = TILES_P * TILES_N
    tiles_c = H * tiles_h
    c = pid // tiles_c
    r = pid % tiles_c
    h = r // tiles_h
    r2 = r % tiles_h
    pt = r2 // TILES_N
    nt = r2 % TILES_N

    s = tl.load(cu_ptr + c)
    e = tl.load(cu_ptr + c + 1)
    lc = e - s
    ratio = H // GROUPS
    g = h // ratio

    offs_k = tl.arange(0, BLOCK_K)
    offs_p = pt * BP_TILE + tl.arange(0, BP_TILE)
    offs_n = nt * BN_TILE + tl.arange(0, BN_TILE)
    pmask = offs_p < P
    nmask = offs_n < N

    drow = h * dt_head_stride + c * CS
    dA_last = tl.load(da_ptr + drow + CS - 1)
    acc = tl.zeros([BP_TILE, BN_TILE], dtype=tl.float32)

    for kb in range(0, lc, BLOCK_K):
        kk = kb + offs_k
        km = kk < lc
        da_k = tl.load(da_ptr + drow + kk, mask=km, other=0.0)
        dt_k = tl.load(dt_ptr + drow + kk, mask=km, other=0.0)
        decay = tl.minimum(dA_last - da_k, 0.0)
        sc = tl.exp(decay) * dt_k
        xv = tl.load(
            x_ptr + (s + kk)[:, None] * x_stride_s + h * P + offs_p[None, :],
            mask=km[:, None] & pmask[None, :], other=0.0)
        bv = tl.load(
            b_ptr + (s + kk)[:, None] * b_stride_s + g * N + offs_n[None, :],
            mask=km[:, None] & nmask[None, :], other=0.0)
        xs = (xv.to(tl.bfloat16) * sc.to(tl.bfloat16)[:, None]).to(tl.bfloat16)
        prod = xs.to(tl.float32)[:, :, None] * bv.to(tl.float32)[:, None, :]
        acc += tl.sum(prod, 0)

    so = (c * H + h) * P * N + offs_p[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + so, acc, mask=pmask[:, None] & nmask[None, :])


def _vec_h15_run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size, states):
    C = cu_chunk_seqlens.numel() - 1
    _, H, P = x.shape
    _, GROUPS, N = B.shape
    bp, bn, bk = 32, 64, 8
    tiles_p = triton.cdiv(P, bp)
    tiles_n = triton.cdiv(N, bn)
    grid = (C * H * tiles_p * tiles_n,)
    _vec_h15_kernel[grid](
        x, B, dt, dA_cumsum, cu_chunk_seqlens, states,
        C, H, P, GROUPS, N, chunk_size,
        H * P, GROUPS * N, C * chunk_size,
        tiles_p, tiles_n, bp, bn, bk)
    return states


def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):
    if not isinstance(cu_chunk_seqlens, torch.Tensor):
        cu_chunk_seqlens = torch.tensor(cu_chunk_seqlens, dtype=torch.int32, device=x.device)
    nchunks = cu_chunk_seqlens.numel() - 1
    seqlen, ngroups, dstate = B.shape
    _, nheads, headdim = x.shape
    chunk_size = int(chunk_size)

    states = torch.empty((nchunks, nheads, headdim, dstate), dtype=torch.float32, device=x.device)
    if nchunks <= 0 or nheads <= 0 or headdim <= 0 or dstate <= 0:
        return states
    if not x.is_contiguous():
        x = x.contiguous()
    if not B.is_contiguous():
        B = B.contiguous()

    ratio = nheads // ngroups
    cfg = dict(_TUNE)
    k1 = f"C{nchunks}_H{nheads}_P{headdim}_G{ngroups}"
    k2 = f"{k1}_N{dstate}_CS{chunk_size}"
    cfg.update(_SHAPE_CFG.get(k1, {}))
    cfg.update(_SHAPE_CFG.get(k2, {}))
    if _OVERRIDE is not None:
        cfg.update(_OVERRIDE)   # v56: override 叠加在 shape 表之上（修复 autotune 扫参失效的 bug）

    vec_key = f"C{nchunks}_H{nheads}_P{headdim}_G{ngroups}_N{dstate}_CS{chunk_size}"
    if int(cfg.get("VEC_H15", 1)) and vec_key == "C8_H16_P32_G4_N64_CS8":
        _vec_h15_run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size, states)
        return states

    BLOCK_P = min(int(cfg["BLOCK_P"]), triton.next_power_of_2(headdim))
    BLOCK_N = min(int(cfg["BLOCK_N"]), triton.next_power_of_2(dstate))
    BLOCK_K = min(int(cfg["BLOCK_K"]), triton.next_power_of_2(max(chunk_size, 1)))
    num_p = triton.cdiv(headdim, BLOCK_P)
    num_n = triton.cdiv(dstate, BLOCK_N)
    n_pn = num_p * num_n
    num_cores = _num_cores()
    grid = max(1, num_cores * int(cfg["NC_MULT"]))
    sched = int(cfg["SCHED"])
    exp2 = int(cfg["EXP2"])
    expskip = int(cfg.get("EXPSKIP", 1))
    sbf16 = int(cfg["SCALE_BF16"])
    # v41 dispatch：只有 dstate < headdim 时把 scale 移到 B 侧（乘法量表：K×N < K×P）
    _sside = int(cfg["SCALE_SIDE"])
    if dstate < headdim:
        _sside = 1
    # num_stages 是 Ascend 后端的软件流水级数（默认 2）。0 表示不显式传，保持 v10 行为。
    ns = int(cfg["NUM_STAGES"])
    launch_kw = {"num_stages": ns} if ns > 0 else {}

    def pick_hb(auto_max):
        """泛化 HB 规则（v15：加入 tile 数下限，防小 shape 只有 1~8 个 tile 空转）：
        P>64 时 M 维已 128，合批只会减少 tile 数 → HB=1；
        P<=64 时取能整除 ratio 的最大 HB，且保证 tile 数 >= 10（20 核的一半）。
        h01/h06 实测：HB=16（8 tile）22.7us → HB=8（16 tile）16.1us，+41%。
        """
        hb = int(cfg["HB"])
        if hb <= 0:
            hb = 1
            if BLOCK_P > 64:
                hb = 1
            else:
                for cand in (16, 8, 4, 2, 1):
                    if cand <= ratio and ratio % cand == 0:
                        tiles = nchunks * ngroups * (ratio // cand) * n_pn
                        if tiles >= 10:
                            hb = cand
                            break
            hb = min(hb, auto_max)
        if ratio % hb != 0:
            hb = 1
        return max(1, min(hb, ratio))

    path = cfg["PATH"]

    # ---- v17 规则化 dispatch：H=128 且 seqlen>=4096 且 P=64 的大形状 → 2-head 打包 ----
    # 依据：同族 h03/h04/h05（H128/G8/4096~16384）v13 快 +21%/+8%/+24%；
    # 探针 H128/G16/8192 快 +16%；H128/2048（h02）的 v8-vs-v13 旧结论「v8 快 20%」**已被推翻**：
    #   2026-11-11 00:45 同进程 A/B（HB=16、T=64 相同，只差 PATH）：v8 慢 **+11.84%**（3 块 +11.47/+11.67/+12.39）；
    #   且 11/08 v46 审计记录「h02 v13+HB16 (-10.2%)」与该 A/B 一致 ⇒ **h02 用 v13 是对的**，故门槛仍设在 4096。
    # 只影响未命中精确 key 的隐藏形状，18 形状集合行为不变。
    if (path == "v8" and nheads == 128 and headdim == 64
            and nchunks * chunk_size >= 4096):
        path = "v13"

    # ---- v13：2 head 拼 M 维 + B 常驻（仅满足布局/UB 约束的形状启用） ----
    if path == "v13":
        pair_ok = (ratio % 2 == 0 and num_p == 1 and BLOCK_P == headdim
                   and 2 * BLOCK_P <= 128
                   and triton.next_power_of_2(headdim) == headdim)
        if pair_ok:
            hb_pair = pick_hb(16)
            if hb_pair % 2:
                hb_pair *= 2                      # HB=1 的形状改成 1 对 2 head
            if hb_pair <= ratio and ratio % hb_pair == 0:
                bk_p = min(int(cfg["BLOCK_K_PAIR"]),
                           triton.next_power_of_2(max(chunk_size, 1)))
                nkb_p = triton.cdiv(chunk_size, bk_p)
                if nkb_p > 4:
                    bk_p = triton.next_power_of_2(
                        max(triton.cdiv(chunk_size, 4), 1))
                    nkb_p = triton.cdiv(chunk_size, bk_p)
                hblk_p = ratio // hb_pair
                per_group_p = hblk_p * n_pn
                per_chunk_p = ngroups * per_group_p
                total_tiles_p = nchunks * per_chunk_p
                _g, _nc = grid, num_cores
                # v83 通用式：tpc=ceil(T/grid) 在 device 侧算，故 grid_eff=ceil(T/ceil(T/grid))
                # 被裁掉的 program 本来 tile 区间就是空的，不改任何 tile 的分配。
                if int(cfg.get("GCLAMP", 1)) and int(sched) == 0 and total_tiles_p > 0:
                    _tpc = (total_tiles_p + grid - 1) // grid
                    _g = max(1, (total_tiles_p + _tpc - 1) // _tpc)
                    _nc = _g
                _chunk_state_pair_kernel[(_g,)](
                    x, B, dt, dA_cumsum, cu_chunk_seqlens, states,
                    total_tiles_p, per_chunk_p, per_group_p, n_pn, num_n,
                    chunk_size, nheads, ratio, headdim, dstate,
                    nheads * headdim, ngroups * dstate, nchunks * chunk_size,
                    hb_pair, nkb_p, BLOCK_P, BLOCK_N, bk_p,
                    _nc, sched, exp2, sbf16, expskip,
                    **launch_kw,
                )
                return states
        path = "v8"          # 不满足条件 → 逐字走 s3 的 v8 路径

    if path == "auto":
        path = "v8" if (headdim <= 64 and BLOCK_P == headdim) else "v7"

    if path == "v8":
        hb = pick_hb(16)
        hblk = ratio // hb
        per_group = hblk * n_pn
        per_chunk = ngroups * per_group
        total_tiles = nchunks * per_chunk
        # 与 deepseek_bresuse 的 auto dispatch 保持一致：tile 太少时退回 v7
        if cfg["PATH"] == "auto" and total_tiles < num_cores:
            path = "v7"
        NKB = triton.cdiv(chunk_size, BLOCK_K)
        if NKB > 4:
            BLOCK_K = triton.next_power_of_2(max(triton.cdiv(chunk_size, 4), 1))
            NKB = triton.cdiv(chunk_size, BLOCK_K)
        if path == "v8":
            _g, _nc = grid, num_cores
            if int(cfg.get("GCLAMP", 1)) and int(sched) == 0 and total_tiles > 0:
                _tpc = (total_tiles + grid - 1) // grid
                _g = max(1, (total_tiles + _tpc - 1) // _tpc)
                _nc = _g
            _bp = int((_OVERRIDE or {}).get("BHOISTP", _TUNE.get("BHOISTP", 0))) and vec_key in (
                    "C8_H32_P128_G8_N128_CS256",   # h18 T=256 -14.72%
                    "C4_H32_P128_G8_N128_CS256",   # h07 T=128 -8.59%
                )
            if _bp:
                _chunk_state_res_kernel_bp[(_g,)](
                    x, B, dt, dA_cumsum, cu_chunk_seqlens, states,
                    total_tiles, per_chunk, per_group, n_pn, num_n,
                    chunk_size, nheads, ratio, headdim, dstate,
                    nheads * headdim, ngroups * dstate, nchunks * chunk_size,
                    hb, NKB, BLOCK_P, BLOCK_N, BLOCK_K, _nc, sched, exp2, sbf16,
                    _sside, 1,
                    **launch_kw,
                )
                return states
            _chunk_state_res_kernel[(_g,)](
                x, B, dt, dA_cumsum, cu_chunk_seqlens, states,
                total_tiles, per_chunk, per_group, n_pn, num_n,
                chunk_size, nheads, ratio, headdim, dstate,
                nheads * headdim, ngroups * dstate, nchunks * chunk_size,
                hb, NKB, BLOCK_P, BLOCK_N, BLOCK_K, _nc, sched, exp2, sbf16,
                _sside,
                **launch_kw,
            )
            return states

    # ---- v7 基线（head 拼 M 维） ----
    hbm = int(cfg["HB"])
    if hbm <= 0:
        # deepseek_bresuse 默认：P=64 且 ratio 偶数时合批 2 个 head
        hbm = 2 if (ratio % 2 == 0 and BLOCK_P == headdim and 2 * BLOCK_P <= 128) else 1
    # HB>1 要求 head 在 x 里首尾相接、M 维不超过 128（UB 红线），且只展开 1/2/4
    if hbm not in (1, 2, 4) or (hbm > 1 and (
            ratio % hbm != 0 or BLOCK_P != headdim or hbm * BLOCK_P > 128)):
        hbm = 1
    per_headn = n_pn
    hb_count = ratio // hbm
    per_group = hb_count * per_headn
    per_chunk = ngroups * per_group
    total_tiles = nchunks * per_chunk
    _chunk_state_fwd_kernel[(grid,)](
        x, B, dt, dA_cumsum, cu_chunk_seqlens, states,
        total_tiles, per_chunk, per_group, per_headn, num_n,
        chunk_size, nheads, ratio, headdim, dstate,
        nheads * headdim, ngroups * dstate, nchunks * chunk_size,
        hbm, BLOCK_P, BLOCK_N, BLOCK_K, grid, sched, exp2, sbf16,
        **launch_kw,
    )
    return states
