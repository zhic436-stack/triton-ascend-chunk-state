"""chunk_state_fwd — Triton-Ascend 融合实现（Mamba-2 SSD intra-chunk state 前向）。

语义（definition.json reference 为唯一权威）：
    scale[h,c,k] = exp(min(dA_cumsum[h,c,C-1] - dA_cumsum[h,c,k], 0)) * dt[h,c,k]
    states[c,h,p,n] = sum_{k<Lc} x[s_c+k, h, p] * scale[h,c,k] * B[s_c+k, g(h), n]
    g(h) = h // (nheads / ngroups),  s_c = cu_chunk_seqlens[c],  Lc = s_{c+1}-s_c

关键优化（相对 v1）：
1. **按 group 复用 B**：同一 group 内相邻 HB 个 head 共享同一块 B。把 HB 个 head 的
   [P] 行拼进 GEMM 的 M 维（HB*BLOCK_P），一次 dot 覆盖 HB 个 head，B 只读一遍
   （v1 每个 head 重读一遍 B，ngroups=8/nheads=128 时 B 流量 16 倍冗余）。
   x 在同一 group 内相邻 head 上是内存连续的，拼接后的 tile 每行是 HB*P 连续元素，
   DMA 效率也更高。
2. BLOCK_K 加大到 128（减少循环次数）。
3. scale 用 fp32 乘到 x 上再 cast bf16（x tile 只有 b tile 的一半宽，UB 更省）。

入口：run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size) -> states fp32
"""

import torch
import triton
import triton.language as tl

_NUM_CORES = None

# tiling（可被本地调参脚本覆盖；正式值是扫参后的结果）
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
    BLOCK_K: tl.constexpr, KMAX: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    HBP: tl.constexpr = HB * BLOCK_P
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, HBP)
    jj = offs_r // BLOCK_P           # 行 -> block 内第几个 head
    pi = offs_r % BLOCK_P            # 行 -> headdim 内第几列
    offs_j = tl.arange(0, HB)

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
        lc = tl.minimum(e - s, KMAX)
        h0 = g * ratio + hb * HB

        p = pp * BLOCK_P + pi
        # 行 -> 输入平面内的线性列偏移。
        # BLOCK_P == headdim 时各 head 在 x 里紧挨着，列偏移就是 0..HBP-1 的连续区间
        # （**必须**写成这种连续形式，否则编译器会降级成 gather，慢 1000 倍）。
        if BLOCK_P == headdim:
            col = pp * BLOCK_P + offs_r
        else:
            col = jj * headdim + p
        pmask = p < headdim
        n = nn * BLOCK_N + offs_n
        nmask = n < dstate

        row_dt = c * chunk_size
        dA_last = tl.load(da_ptr + (h0 + offs_j) * dt_head_stride + row_dt + (chunk_size - 1))

        acc = tl.zeros([HBP, BLOCK_N], dtype=tl.float32)
        # 静态 trip count（KMAX=chunk_size）→ 编译器可展开/流水；尾 chunk 靠 kmask 跳过
        for k0 in tl.static_range(0, KMAX, BLOCK_K):
            kk = k0 + offs_k
            kmask = kk < lc
            xo = (s + kk)[:, None] * x_stride_s + h0 * headdim + col[None, :]
            xv = tl.load(x_ptr + xo, mask=kmask[:, None] & pmask[None, :], other=0.0)
            bo = (s + kk)[:, None] * b_stride_s + g * dstate + n[None, :]
            bv = tl.load(b_ptr + bo, mask=kmask[:, None] & nmask[None, :], other=0.0)

            krow = row_dt + kk
            dA_k = tl.load(
                da_ptr + (h0 + offs_j)[None, :] * dt_head_stride + krow[:, None],
                mask=kmask[:, None], other=0.0,
            )
            dt_k = tl.load(
                dt_ptr + (h0 + offs_j)[None, :] * dt_head_stride + krow[:, None],
                mask=kmask[:, None], other=0.0,
            )
            sc = tl.exp(tl.minimum(dA_last[None, :] - dA_k, 0.0)) * dt_k      # [BK, HB]

            if HB == 1:
                # 单 head 时不需要 reshape，避免无谓的 layout 转换
                xs = (xv.to(tl.float32) * sc).to(tl.bfloat16)
            else:
                x3 = tl.reshape(xv, (BLOCK_K, HB, BLOCK_P))
                xs = tl.reshape((x3 * sc[:, :, None]).to(tl.bfloat16), (BLOCK_K, HBP))
            acc = tl.dot(tl.trans(xs), bv, acc)

        so = (c * nheads + h0) * (headdim * dstate) + col[:, None] * dstate + n[None, :]
        tl.store(out_ptr + so, acc, mask=pmask[:, None] & nmask[None, :])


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
    hb = _HB if ratio % _HB == 0 else 1
    BLOCK_P = min(_BLOCK_P, triton.next_power_of_2(headdim))
    BLOCK_N = min(_BLOCK_N, triton.next_power_of_2(dstate))
    KMAX = triton.next_power_of_2(max(chunk_size, 1))
    BLOCK_K = min(_BLOCK_K, KMAX)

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
        hb, BLOCK_P, BLOCK_N, BLOCK_K, KMAX, num_cores,
    )
    return states
