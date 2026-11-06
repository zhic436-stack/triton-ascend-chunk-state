"""chunk_state_fwd — Triton-Ascend 融合实现（Mamba-2 SSD intra-chunk state 前向）。

语义（definition.json reference 为唯一权威）：
    scale[h,c,k] = exp(min(dA_cumsum[h,c,C-1] - dA_cumsum[h,c,k], 0)) * dt[h,c,k]
    states[c,h,p,n] = sum_{k<Lc} x[s_c+k, h, p] * scale[h,c,k] * B[s_c+k, g(h), n]
    g(h) = h // (nheads / ngroups),  s_c = cu_chunk_seqlens[c],  Lc = s_{c+1}-s_c

实现要点
--------
1. **按 group 复用 B + 拼 head 进 M 维**：同一 group 内相邻 HB 个 head 共享同一块 B，
   且它们在 x 里首尾相接，所以一次 `[BK, HB*BP]` 的**连续**加载就覆盖 HB 个 head，
   一次 `dot((HB*BP, BK), (BK, BN))` 同时算完 HB 个 head，B 只搬一次。
   （M 维不同 head 的 scale 用 `tl.where` 按列选，纯 2D 广播，不依赖 3D reshape ——
   triton-ascend 3.6 上 `tl.reshape` 到 3D 会报 UnsupportedLanguageConstruct。）
2. **地址必须仿射**：列偏移只能是 `pp*BLOCK_P + arange(...)`。一旦用
   `arange(HBP) % BLOCK_P` 这类非仿射下标，triton-ascend 会把整块 DMA 降级成逐元素
   gather，实测慢 250~5000 倍。
3. scale 在 fp32 里算好后乘到 x（x tile 宽度只有 b 的一半），再 cast bf16 送 Cube；
   acc 全程 fp32，最后一次 store 成 fp32 states。
4. 尾 chunk 用 cu_chunk_seqlens 给出的 Lc 做 mask，不读越界 token；dA_last 取
   `chunk_size-1` 位置（不是 Lc-1）。

入口：run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size) -> states fp32
"""

import torch
import triton
import triton.language as tl

_NUM_CORES = None

# tiling（可被本地调参脚本覆盖；正式值是扫参后的结果）
# _HB 取 1 / 2 / 4（一个 tile 里合批几个 head）；>1 时要求 BLOCK_P == headdim，
# 否则 host 侧会自动退化回 1。实测 2 最优：4 的 acc [256,128] fp32 要 128KB UB，只能配 BK=32/64，反而更慢。
_HB = 2
_BLOCK_P = 64
_BLOCK_N = 128
_BLOCK_K = 128


def _num_cores():
    """AI Core 数（缓存：每次调用都查设备属性会白白多几十 µs）。"""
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
def _chunk_state_fwd_kernel(
    x_ptr, b_ptr, dt_ptr, da_ptr, cu_ptr, out_ptr,
    total_tiles, per_chunk, per_group, per_headn, num_n,
    chunk_size, nheads, ratio, headdim, dstate,
    x_stride_s, b_stride_s, dt_head_stride,
    HB: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    MB: tl.constexpr = HB * BLOCK_P
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, MB)
    stride_head = headdim * dstate

    # 每个核拿一段连续 tile（而不是 stride=NUM_CORES 跳着拿），让相邻 tile 共享 (c,g) → B 命中 L2
    tpc = (total_tiles + NUM_CORES - 1) // NUM_CORES
    t_begin = pid * tpc
    t_end = tl.minimum(t_begin + tpc, total_tiles)

    for t in range(t_begin, t_end):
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
            sc0 = tl.exp(tl.minimum(
                dA_last0 - tl.load(da_ptr + h0 * dt_head_stride + krow, mask=kmask, other=0.0),
                0.0,
            )) * tl.load(dt_ptr + h0 * dt_head_stride + krow, mask=kmask, other=0.0)
            if HB > 1:
                sc1 = tl.exp(tl.minimum(
                    dA_last1 - tl.load(da_ptr + (h0 + 1) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0,
                )) * tl.load(dt_ptr + (h0 + 1) * dt_head_stride + krow, mask=kmask, other=0.0)
                scm = tl.where(sel1, sc0[:, None], sc1[:, None])
            else:
                scm = sc0[:, None]
            if HB > 2:
                sc2 = tl.exp(tl.minimum(
                    dA_last2 - tl.load(da_ptr + (h0 + 2) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0,
                )) * tl.load(dt_ptr + (h0 + 2) * dt_head_stride + krow, mask=kmask, other=0.0)
                sc3 = tl.exp(tl.minimum(
                    dA_last3 - tl.load(da_ptr + (h0 + 3) * dt_head_stride + krow,
                                       mask=kmask, other=0.0),
                    0.0,
                )) * tl.load(dt_ptr + (h0 + 3) * dt_head_stride + krow, mask=kmask, other=0.0)
                scm = tl.where(sel3, tl.where(sel2, scm, sc2[:, None]), sc3[:, None])
            xs = (xv.to(tl.float32) * scm).to(tl.bfloat16)
            acc = tl.dot(tl.trans(xs), bv, acc)

        so = (c * nheads + h0) * stride_head + col[:, None] * dstate + n[None, :]
        tl.store(out_ptr + so, acc, mask=smask)


def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):
    if not isinstance(cu_chunk_seqlens, torch.Tensor):
        cu_chunk_seqlens = torch.tensor(
            cu_chunk_seqlens, dtype=torch.int32, device=x.device
        )
    nchunks = cu_chunk_seqlens.numel() - 1
    seqlen, ngroups, dstate = B.shape
    _, nheads, headdim = x.shape
    chunk_size = int(chunk_size)

    states = torch.empty(
        (nchunks, nheads, headdim, dstate), dtype=torch.float32, device=x.device
    )
    if nchunks <= 0 or nheads <= 0 or headdim <= 0 or dstate <= 0:
        return states

    if not x.is_contiguous():
        x = x.contiguous()
    if not B.is_contiguous():
        B = B.contiguous()

    ratio = nheads // ngroups
    BLOCK_P = min(_BLOCK_P, triton.next_power_of_2(headdim))
    # 拼 head 的前提升 head 在 x 里首尾相接（BLOCK_P == headdim），否则会读到别的 head
    hb = _HB if (ratio % _HB == 0 and _HB > 1 and BLOCK_P == headdim) else 1
    BLOCK_N = min(_BLOCK_N, triton.next_power_of_2(dstate))
    BLOCK_K = min(_BLOCK_K, triton.next_power_of_2(max(chunk_size, 1)))

    num_p = triton.cdiv(headdim, BLOCK_P)
    num_n = triton.cdiv(dstate, BLOCK_N)
    per_headn = num_p * num_n
    hb_count = ratio // hb
    per_group = hb_count * per_headn
    per_chunk = ngroups * per_group
    total_tiles = nchunks * per_chunk

    num_cores = _num_cores()
    _chunk_state_fwd_kernel[(num_cores,)](
        x, B, dt, dA_cumsum, cu_chunk_seqlens, states,
        total_tiles, per_chunk, per_group, per_headn, num_n,
        chunk_size, nheads, ratio, headdim, dstate,
        nheads * headdim, ngroups * dstate, nchunks * chunk_size,
        hb, BLOCK_P, BLOCK_N, BLOCK_K, num_cores,
    )
    return states
