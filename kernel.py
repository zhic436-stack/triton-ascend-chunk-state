"""03 chunk_state_fwd - hy4 v6 (v4 + adaptive BLOCK_K<=256 + grid scaling)

语义与官方 definition.reference 一致：
  scale[h,c,k] = exp(min(dA_cs[h,c,CS-1] - dA_cs[h,c,k], 0)) * dt[h,c,k]
  states[c,h,p,n] = Σ_k x[s_c+k,h,p] * scale[h,c,k] * B[s_c+k,g(h),n]

性能设计（针对 910B4 / num_aicore=20）：
  1) persistent kernel：grid=(num_aicore,)，核内 for t in range(pid, total_tiles, NUM_CORES)，
     消除 3D 大 grid 的调度开销；
  2) 同 group 的 NH=2 个 head 合并进一个 tile：B 只读一次，供 2 个 head 的 dot 复用
     （主实现每 head 重读 B，H/G=16 时有 16 倍冗余）；
  3) scale 乘进 B（而非 x）：scale 只需 [BK] 一维，da/dt/dA_last 都是小向量，
     UB 占用远小于 [BP,BK] 广播版本；
  4) BK=min(256,max(32,next_power_of_2(CS)))（公开 CS=256 → BK=256，
     单次 k 迭代覆盖整 chunk）/ BN=128 / BP=64，acc fp32，tl.dot 标准 Cube 写法；
     小 chunk 自动降到 >=32，避免 UB 浪费与非法 dot K；
  5) 尾 chunk 用 cu_chunk_seqlens 的 Lc mask，dA_last 固定取 CS-1；
  6) grid=(num_aicore * _NC_MULT,)：_NC_MULT=1 用物理核数，=2 用双倍 block
     隐藏访存延迟（实测后者略优，两者均 2/2 精度通过）。

NH 由 host 按 RATIO=H//G 自动选：RATIO 为偶数时 2，否则 1（保证合批的 head 同组）。
入口：run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size) -> states fp32
"""
# v6: BK follows chunk_size (public CS=256 -> BK=256); small chunks fall back to >=32
#      so hidden cs=8/16/32 cases keep a legal tl.dot K and do not waste UB.
import torch
import triton
import triton.language as tl

_NC_MULT = 2  # v6: grid = num_aicore * _NC_MULT

_NUM_CORES = None


def _num_cores():
    global _NUM_CORES
    if _NUM_CORES is None:
        try:
            import triton.runtime.driver as driver

            dev = torch.npu.current_device()
            _NUM_CORES = int(
                driver.active.utils.get_device_properties(dev)["num_aicore"]
            )
        except Exception:
            _NUM_CORES = 20
    return _NUM_CORES


@triton.jit
def _chunk_state_v2(
    X, B, DT, DA, CU, ST,
    sx_l, sx_h, sx_p,
    sb_l, sb_g, sb_n,
    sdt_h, sdt_c, sdt_k,
    sda_h, sda_c, sda_k,
    ss_c, ss_h, ss_p, ss_n,
    total_tiles, per_chunk, per_group, per_j, num_n,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
    CS: tl.constexpr, RATIO: tl.constexpr,
    BP: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    NH: tl.constexpr, NUM_CORES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_p = tl.arange(0, BP)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for t in range(pid, total_tiles, NUM_CORES):
        c = t // per_chunk
        rem = t % per_chunk
        g = rem // per_group
        rem2 = rem % per_group
        j = rem2 // per_j
        rem3 = rem2 % per_j
        pp = rem3 // num_n
        nn = rem3 % num_n

        h0 = g * RATIO + j * NH
        s = tl.load(CU + c).to(tl.int32)
        e = tl.load(CU + c + 1).to(tl.int32)
        Lc = e - s

        p = pp * BP + offs_p
        n = nn * BN + offs_n
        pmask = p < P
        nmask = n < N

        if NH == 2:
            # ---- 双 head 合批：B 只读一次，两份 acc 各自累加 ----
            h1 = h0 + 1
            acc0 = tl.zeros((BP, BN), dtype=tl.float32)
            acc1 = tl.zeros((BP, BN), dtype=tl.float32)
            for k0 in range(0, Lc, BK):
                kk = k0 + offs_k
                kmask = kk < Lc
                b = tl.load(
                    B + (s + kk[:, None]) * sb_l + g * sb_g + n[None, :] * sb_n,
                    mask=kmask[:, None] & nmask[None, :], other=0,
                )
                bf = b.to(tl.float32)

                x0 = tl.load(
                    X + (s + kk[:, None]) * sx_l + h0 * sx_h + p[None, :] * sx_p,
                    mask=kmask[:, None] & pmask[None, :], other=0,
                )
                da0 = tl.load(DA + h0 * sda_h + c * sda_c + kk * sda_k,
                              mask=kmask, other=0)
                dt0 = tl.load(DT + h0 * sdt_h + c * sdt_c + kk * sdt_k,
                              mask=kmask, other=0)
                dl0 = tl.load(DA + h0 * sda_h + c * sda_c + (CS - 1) * sda_k)
                sc0 = tl.where(kmask, tl.exp(tl.minimum(dl0 - da0, 0.0)) * dt0, 0.0)
                bs0 = (bf * sc0[:, None]).to(tl.bfloat16)
                acc0 = tl.dot(tl.trans(x0), bs0, acc0)

                x1 = tl.load(
                    X + (s + kk[:, None]) * sx_l + h1 * sx_h + p[None, :] * sx_p,
                    mask=kmask[:, None] & pmask[None, :], other=0,
                )
                da1 = tl.load(DA + h1 * sda_h + c * sda_c + kk * sda_k,
                              mask=kmask, other=0)
                dt1 = tl.load(DT + h1 * sdt_h + c * sdt_c + kk * sdt_k,
                              mask=kmask, other=0)
                dl1 = tl.load(DA + h1 * sda_h + c * sda_c + (CS - 1) * sda_k)
                sc1 = tl.where(kmask, tl.exp(tl.minimum(dl1 - da1, 0.0)) * dt1, 0.0)
                bs1 = (bf * sc1[:, None]).to(tl.bfloat16)
                acc1 = tl.dot(tl.trans(x1), bs1, acc1)

            tl.store(
                ST + c * ss_c + h0 * ss_h + p[:, None] * ss_p + n[None, :] * ss_n,
                acc0, mask=pmask[:, None] & nmask[None, :],
            )
            tl.store(
                ST + c * ss_c + h1 * ss_h + p[:, None] * ss_p + n[None, :] * ss_n,
                acc1, mask=(h1 < H) & pmask[:, None] & nmask[None, :],
            )
        else:
            # ---- 单 head（RATIO 为奇数，无法合批）----
            acc = tl.zeros((BP, BN), dtype=tl.float32)
            dA_last = tl.load(DA + h0 * sda_h + c * sda_c + (CS - 1) * sda_k)
            for k0 in range(0, Lc, BK):
                kk = k0 + offs_k
                kmask = kk < Lc
                b = tl.load(
                    B + (s + kk[:, None]) * sb_l + g * sb_g + n[None, :] * sb_n,
                    mask=kmask[:, None] & nmask[None, :], other=0,
                )
                x = tl.load(
                    X + (s + kk[:, None]) * sx_l + h0 * sx_h + p[None, :] * sx_p,
                    mask=kmask[:, None] & pmask[None, :], other=0,
                )
                da = tl.load(DA + h0 * sda_h + c * sda_c + kk * sda_k,
                             mask=kmask, other=0)
                dt = tl.load(DT + h0 * sdt_h + c * sdt_c + kk * sdt_k,
                             mask=kmask, other=0)
                sc = tl.where(kmask, tl.exp(tl.minimum(dA_last - da, 0.0)) * dt, 0.0)
                bs = (b.to(tl.float32) * sc[:, None]).to(tl.bfloat16)
                acc = tl.dot(tl.trans(x), bs, acc)
            tl.store(
                ST + c * ss_c + h0 * ss_h + p[:, None] * ss_p + n[None, :] * ss_n,
                acc, mask=pmask[:, None] & nmask[None, :],
            )


def run(B, x, dt, dA_cumsum, cu_chunk_seqlens, chunk_size):
    """intra-chunk state 前向 -> states[nchunks,H,P,N] fp32。"""
    nchunks = cu_chunk_seqlens.numel() - 1
    H, _, CS = dt.shape
    G, N = B.shape[1], B.shape[2]
    P = x.shape[2]
    states = torch.empty(
        (nchunks, H, P, N), dtype=torch.float32, device=x.device
    )
    if nchunks <= 0:
        return states

    RATIO = H // G
    NH = 2 if RATIO % 2 == 0 else 1
    BP, BN, BK = 64, 128, min(256, max(32, triton.next_power_of_2(CS)))

    num_p = triton.cdiv(P, BP)
    num_n = triton.cdiv(N, BN)
    per_j = num_p * num_n
    per_group = triton.cdiv(RATIO, NH) * per_j
    per_chunk = G * per_group
    total_tiles = nchunks * per_chunk
    nc = _num_cores() * _NC_MULT

    _chunk_state_v2[(nc,)](
        x, B, dt, dA_cumsum, cu_chunk_seqlens, states,
        x.stride(0), x.stride(1), x.stride(2),
        B.stride(0), B.stride(1), B.stride(2),
        dt.stride(0), dt.stride(1), dt.stride(2),
        dA_cumsum.stride(0), dA_cumsum.stride(1), dA_cumsum.stride(2),
        states.stride(0), states.stride(1), states.stride(2), states.stride(3),
        total_tiles, per_chunk, per_group, per_j, num_n,
        H, G, P, N, CS, RATIO, BP, BN, BK, NH, nc,
    )
    return states
