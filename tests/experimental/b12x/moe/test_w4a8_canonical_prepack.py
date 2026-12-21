"""Bit-exact algebraic proof, contract, and SM120 GPU parity tests for W4A8 canonical prepack."""

from __future__ import annotations

import gc
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.geglu import MoEDynamicKernelGeglu
from b12x.moe._shared.kernels.relu2 import MoEDynamicKernelRelu2
from b12x.moe._shared.kernels.silu import (
    MoEDynamicKernelSilu,
    MoEDynamicKernelSwiGLUOAI,
)
from b12x.moe._shared.kernels.situ import MoEDynamicKernelSitu
from b12x.moe._shared.kernels.tiny_decode import (
    MoETinyDecodeKernelBackend,
    MoETinyDecodeKernelBackendPhase1,
    MoETinyDecodeKernelBackendPhase2,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    W4A8_WEIGHT_PACK_STANDARD,
    apply_w4a8_canonical_lane_u32,
    apply_w4a8_nibble_split_u32,
    get_compiled_w4a8_weight_pack,
    invert_w4a8_canonical_lane_u32,
    invert_w4a8_nibble_split_u32,
    normalize_w4a8_weight_pack,
    repack_w4a8_weights,
    require_compiled_w4a8_weight_pack,
    require_matching_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)
from b12x.moe._shared.kernels.w4a8_compact_activation import (
    W4A8CompactMicroActivationKernel,
)
from b12x.moe._shared.kernels.w4a8_compact_micro import (
    _DirectW4A8CompactLaunch,
    launch_w4a8_compact_micro,
)
from b12x.moe._shared.kernels.w4a8_compact_projection import (
    W4A8CompactCoalescedFC1Kernel,
    W4A8CompactCoalescedFC2Kernel,
    W4A8CompactMicroProjectionActivationKernel,
    W4A8CompactMicroProjectionKernel,
)
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe.fused_moe._impl import (
    _PreparedW4A8Weights,
    _decode_dynamic_w4a8_weight_pack,
    _encode_dynamic_launch_policy,
    _logical_weight_to_w4a8_rp_inplace,
    _w4a8_prepared_dict,
    _w4a8_weight_pack_of,
)


# -----------------------------------------------------------------------------
# Pure-Python PTX Instruction Models (Bit-Exact Emulation of SM120 Intrinsics)
# -----------------------------------------------------------------------------


def _u32_to_i32_tensor(x_i64: torch.Tensor) -> torch.Tensor:
    u = x_i64 & 0xFFFFFFFF
    return torch.where(u >= 0x80000000, u - 0x100000000, u).to(torch.int32)


def _i32_tensor_to_u32_i64(x_i32: torch.Tensor) -> torch.Tensor:
    return x_i32.to(torch.int64) & 0xFFFFFFFF


def _ptx_prmt(a: int, b: int, sel: int) -> int:
    """Bit-exact model of PTX ``prmt.b32`` (default mode, 8 source bytes)."""
    src = [(a >> (8 * i)) & 0xFF for i in range(4)] + [
        (b >> (8 * i)) & 0xFF for i in range(4)
    ]
    out = 0
    for i in range(4):
        idx = (sel >> (4 * i)) & 0x7
        out |= src[idx] << (8 * i)
    return out


def _ptx_e2m1x8_to_qmma(word: int) -> tuple[int, int]:
    """Bit-exact model of ``e2m1x8_to_qmma_e2m1x8`` in ``mma.py``."""
    word &= 0xFFFFFFFF
    s = (word << 2) & 0xFFFFFFFF
    t = (word >> 2) & 0xFFFFFFFF
    lo = _ptx_prmt(s, t, 0x5140) & 0x3C3C3C3C
    hi = _ptx_prmt(s, t, 0x7362) & 0x3C3C3C3C
    return lo, hi


def _ptx_e2m1x8_to_qmma_presplit(word: int) -> tuple[int, int]:
    """Bit-exact model of ``e2m1x8_to_qmma_e2m1x8_presplit`` in ``mma.py``."""
    word &= 0xFFFFFFFF
    lo = ((word << 2) & 0xFFFFFFFF) & 0x3C3C3C3C
    hi = ((word >> 2) & 0xFFFFFFFF) & 0x3C3C3C3C
    return lo, hi


def _ptx_e2m1x8_unsplit_nibbles(word: int) -> int:
    """Bit-exact model of ``e2m1x8_unsplit_nibbles`` in ``mma.py``."""
    word &= 0xFFFFFFFF
    lo = word & 0x0F0F0F0F
    hi = (word >> 4) & 0x0F0F0F0F
    lo = (lo | (lo >> 4)) & 0x00FF00FF
    hi = (hi | (hi >> 4)) & 0x00FF00FF
    return _ptx_prmt(lo, hi, 0x6420)


_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _decode_qmma_e2m1_bytes(reg: int) -> list[float]:
    """Decode 4 E2M1 nibbles from bits 5:2 of each byte in a QMMA register."""
    return [_E2M1_LUT[((reg >> (8 * i + 2)) & 0xF)] for i in range(4)]


# -----------------------------------------------------------------------------
# 1. Exact Bit-Level Algebraic Identity Proofs
# -----------------------------------------------------------------------------


def test_nibble_split_bijection_and_presplit_ptx_identity_all_256_bytes():
    """Verify exact 32-bit identity across ALL 256 byte values in all 4 lanes."""
    all_bytes = torch.arange(256, dtype=torch.int64)
    words_list = []
    for byte_lane in range(4):
        words_list.append(all_bytes << (8 * byte_lane))
    # Also test replicated byte patterns (0xBB_BB_BB_BB) and random uint32 words.
    words_list.append(
        all_bytes | (all_bytes << 8) | (all_bytes << 16) | (all_bytes << 24)
    )
    rng = torch.Generator().manual_seed(2026)
    rand_u32 = torch.randint(0, 1 << 32, (2048,), dtype=torch.int64, generator=rng)
    words_list.append(rand_u32)

    all_i32 = _u32_to_i32_tensor(torch.cat(words_list))
    presplit = apply_w4a8_nibble_split_u32(all_i32)
    restored = invert_w4a8_nibble_split_u32(presplit)
    assert torch.equal(restored, all_i32)
    assert torch.equal(
        apply_w4a8_nibble_split_u32(invert_w4a8_nibble_split_u32(all_i32)), all_i32
    )

    raw_ints = _i32_tensor_to_u32_i64(all_i32).tolist()
    pre_ints = _i32_tensor_to_u32_i64(presplit).tolist()
    for raw_w, pre_w in zip(raw_ints, pre_ints):
        # 1) Presplit decode is 32-bit IDENTICAL to standard decode.
        std_lo, std_hi = _ptx_e2m1x8_to_qmma(raw_w)
        pre_lo, pre_hi = _ptx_e2m1x8_to_qmma_presplit(pre_w)
        assert pre_lo == std_lo
        assert pre_hi == std_hi

        # 2) PTX e2m1x8_unsplit_nibbles exactly inverts apply_w4a8_nibble_split_u32.
        assert _ptx_e2m1x8_unsplit_nibbles(pre_w) == raw_w


def test_canonical_lane_bijection_and_phase12_prmt_equivalence():
    """Verify standard (2-LDS + prmt.b32 + e2m1x8) == canonical_presplit (1-LDS + presplit)."""
    rng = torch.Generator().manual_seed(42)
    # Shape [batch, r8=8, cgrp=4, n8=4] in int32
    std_w = _u32_to_i32_tensor(
        torch.randint(0, 1 << 32, (4, 8, 4, 4), dtype=torch.int64, generator=rng)
    )

    canon_lane = apply_w4a8_canonical_lane_u32(std_w)
    assert torch.equal(invert_w4a8_canonical_lane_u32(canon_lane), std_w)
    assert torch.equal(
        apply_w4a8_canonical_lane_u32(invert_w4a8_canonical_lane_u32(std_w)),
        std_w,
    )

    canon_presplit = apply_w4a8_nibble_split_u32(canon_lane)

    # Check every lane (r8, cgrp) in a warp:
    # Standard Phase1/Phase2 computes:
    #   lo_cgrp = cgrp >> 1, hi_cgrp = lo_cgrp + 2, sel = 0x5410 if (cgrp & 1) == 0 else 0x7632
    #   b_word = prmt(std[r8, lo_cgrp, n8], std[r8, hi_cgrp, n8], sel)
    #   (b0, b1) = e2m1x8_to_qmma_e2m1x8(b_word)
    # Canonical-presplit computes:
    #   (b0, b1) = e2m1x8_to_qmma_e2m1x8_presplit(canon_presplit[r8, cgrp, n8])
    std_u = _i32_tensor_to_u32_i64(std_w)
    pre_u = _i32_tensor_to_u32_i64(canon_presplit)
    for b in range(4):
        for r8 in range(8):
            for cgrp in range(4):
                lo_c = cgrp >> 1
                hi_c = lo_c + 2
                sel = 0x5410 if (cgrp & 1) == 0 else 0x7632
                for n8 in range(4):
                    w_lo = int(std_u[b, r8, lo_c, n8].item())
                    w_hi = int(std_u[b, r8, hi_c, n8].item())
                    std_b0, std_b1 = _ptx_e2m1x8_to_qmma(_ptx_prmt(w_lo, w_hi, sel))
                    pre_word = int(pre_u[b, r8, cgrp, n8].item())
                    pre_b0, pre_b1 = _ptx_e2m1x8_to_qmma_presplit(pre_word)
                    assert pre_b0 == std_b0
                    assert pre_b1 == std_b1


def test_k32_dot_product_0ulp_identity_across_all_consumer_families():
    """Prove 0-ULP K32 dot-product identity for standard, persistent/compact, and tiny_decode."""
    rng = torch.Generator().manual_seed(1337)
    # 16 rows x 32 K-elements packed as 4 int32 words (8 nibbles each), shape [16, cgrp=4, 1].
    w_words = _u32_to_i32_tensor(
        torch.randint(0, 1 << 32, (16, 4, 1), dtype=torch.int64, generator=rng)
    )
    # Random activation vector a[0..31] (using exact representable floats).
    a_vec = torch.randint(-8, 9, (32,), generator=rng).to(torch.float32) * 0.25

    w_u = _i32_tensor_to_u32_i64(w_words[:, :, 0])
    # Reference K32 dot product in exact FP32 per row:
    ref_dots = []
    for r in range(16):
        s = 0.0
        for c in range(4):
            w = int(w_u[r, c].item())
            for nib in range(8):
                s += _E2M1_LUT[(w >> (4 * nib)) & 0xF] * float(
                    a_vec[8 * c + nib].item()
                )
        ref_dots.append(s)

    # Transform to canonical_presplit along axis -2 (cgrp):
    w_canon_pre = apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(w_words))
    pre_u = _i32_tensor_to_u32_i64(w_canon_pre[:, :, 0])

    # 1) Standard m16n8k32 & Persistent/Compact m16n8k32 (A=canonical [4c..4c+3, 16+4c..16+4c+3]):
    for r in range(16):
        acc = 0.0
        for c in range(4):
            pre_w = int(pre_u[r, c].item())
            reg0, reg1 = _ptx_e2m1x8_to_qmma_presplit(pre_w)
            w0_vals = _decode_qmma_e2m1_bytes(reg0)
            w1_vals = _decode_qmma_e2m1_bytes(reg1)
            # Canonical activation fragment for lane c (y_fp8_ptx / inter_fp8 b12x_order=False):
            a0_vals = [float(a_vec[4 * c + i].item()) for i in range(4)]
            a1_vals = [float(a_vec[16 + 4 * c + i].item()) for i in range(4)]
            for i in range(4):
                acc += w0_vals[i] * a0_vals[i] + w1_vals[i] * a1_vals[i]
        assert acc == ref_dots[r], f"row {r}: {acc} != {ref_dots[r]}"

    # 2) Tiny-decode consumer: e2m1x8_unsplit_nibbles + canonical activation loads (4*c, 16+4*c):
    for r in range(16):
        acc = 0.0
        for c in range(4):
            pre_w = int(pre_u[r, c].item())
            unsplit_w = _ptx_e2m1x8_unsplit_nibbles(pre_w)
            for jp in range(4):
                k_base = 4 * c + (2 * jp if jp < 2 else 16 + 2 * (jp - 2))
                w_lo = _E2M1_LUT[(unsplit_w >> (8 * jp)) & 0xF]
                w_hi = _E2M1_LUT[(unsplit_w >> (8 * jp + 4)) & 0xF]
                acc += w_lo * float(a_vec[k_base].item()) + w_hi * float(
                    a_vec[k_base + 1].item()
                )
        assert acc == ref_dots[r], f"tiny_decode row {r}: {acc} != {ref_dots[r]}"


def test_repack_w4a8_weights_and_cpu_inplace_agreement():
    """Verify repack_w4a8_weights and _logical_weight_to_w4a8_rp_inplace agree bit-for-bit."""
    rng = torch.Generator().manual_seed(99)
    # 2 experts, N=256, K=128 (exact 1 N-tile x 1 K-tile)
    w_raw = torch.randint(0, 256, (2, 256, 64), dtype=torch.uint8, generator=rng)
    w_sf = torch.randint(1, 200, (2, 256, 4), dtype=torch.uint8, generator=rng)

    rp_std_ref, sfb_std = repack_w4a8_weights(
        w_raw, w_sf, weight_pack=W4A8_WEIGHT_PACK_STANDARD
    )
    rp_pre_ref, sfb_pre = repack_w4a8_weights(
        w_raw, w_sf, weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )
    rp_default, sfb_default = repack_w4a8_weights(w_raw, w_sf)
    assert torch.equal(rp_std_ref, rp_default)
    assert torch.equal(sfb_std, sfb_pre)
    assert torch.equal(sfb_std, sfb_default)
    assert not torch.equal(rp_std_ref, rp_pre_ref)

    # Transforming standard -> canonical_presplit along cgrp dim (-2) matches directly repacked:
    std_8d = rp_std_ref.reshape(2, 1, 1, 4, 8, 8, 4, 4)
    retransformed = apply_w4a8_nibble_split_u32(
        apply_w4a8_canonical_lane_u32(std_8d)
    ).reshape_as(rp_pre_ref)
    assert torch.equal(retransformed, rp_pre_ref)

    # CPU path of _logical_weight_to_w4a8_rp_inplace matches repack_w4a8_weights bit-for-bit:
    for pack in (W4A8_WEIGHT_PACK_STANDARD, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT):
        rp_inplace = _logical_weight_to_w4a8_rp_inplace(
            w_raw.clone(), size_k=128, size_n=256, weight_pack=pack
        )
        expected = (
            rp_std_ref if pack == W4A8_WEIGHT_PACK_STANDARD else rp_pre_ref
        ).reshape(-1)
        assert torch.equal(rp_inplace.view(torch.int32).reshape(-1), expected)

    # Also test rotated / gated half-aligned shape (N=512, K=128, rot=256, half=256):
    w_gate_up = torch.randint(0, 256, (1, 512, 64), dtype=torch.uint8, generator=rng)
    rp_gu_std = _logical_weight_to_w4a8_rp_inplace(
        w_gate_up.clone(),
        size_k=128,
        size_n=512,
        row_rotation=256,
        gated_half_rows=256,
        weight_pack=W4A8_WEIGHT_PACK_STANDARD,
    ).view(torch.int32)
    rp_gu_pre = _logical_weight_to_w4a8_rp_inplace(
        w_gate_up.clone(),
        size_k=128,
        size_n=512,
        row_rotation=256,
        gated_half_rows=256,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    ).view(torch.int32)
    rp_gu_std_8d = rp_gu_std.reshape(1, 2, 1, 4, 8, 8, 4, 4)
    rp_gu_pre_8d = rp_gu_pre.reshape(1, 2, 1, 4, 8, 8, 4, 4)
    assert torch.equal(
        apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(rp_gu_std_8d)),
        rp_gu_pre_8d,
    )


def test_n64_repack_canonical_presplit_algebra():
    """Verify TP4 n64_repack (N=576, K=5120/576) preserves exact K32 cgrp=0..3 geometry."""
    rng = torch.Generator().manual_seed(576)
    # Emulate _qweight_to_w4a8_n64_kernel layout: [E=1, n_tiles=2, k32=18, n32=4, r8=8, cgrp=4, n8=4]
    std_n64 = _u32_to_i32_tensor(
        torch.randint(
            0, 1 << 32, (1, 2, 18, 4, 8, 4, 4), dtype=torch.int64, generator=rng
        )
    )
    pre_n64 = apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(std_n64))
    std_u = _i32_tensor_to_u32_i64(std_n64)
    # Emulate exact Triton _qweight_to_w4a8_n64_kernel formulas for CANONICAL_PRESPLIT=True:
    for cgrp in range(4):
        lo_c = cgrp >> 1
        hi_c = lo_c + 2
        half_shift = (cgrp & 1) * 16
        w_lo = (std_u[..., lo_c, :] >> half_shift) & 0xFFFF
        w_hi = (std_u[..., hi_c, :] >> half_shift) & 0xFFFF
        w = w_lo | (w_hi << 16)
        w_split = _u32_to_i32_tensor(
            (w & 0x0000000F)
            | ((w & 0x000000F0) << 4)
            | ((w & 0x00000F00) << 8)
            | ((w & 0x0000F000) << 12)
            | ((w & 0x000F0000) >> 12)
            | ((w & 0x00F00000) >> 8)
            | ((w & 0x0F000000) >> 4)
            | (w & 0xF0000000)
        )
        assert torch.equal(w_split, pre_n64[..., cgrp, :])


# -----------------------------------------------------------------------------
# 2. Atomic Typed Contract & Fail-Fast Mismatch Across EVERY W4A8 Consumer
# -----------------------------------------------------------------------------


def test_weight_pack_normalization_and_mismatch_helper():
    assert W4A8_DEFAULT_WEIGHT_PACK == W4A8_WEIGHT_PACK_STANDARD
    assert normalize_w4a8_weight_pack(None) == W4A8_WEIGHT_PACK_STANDARD
    assert normalize_w4a8_weight_pack("standard") == W4A8_WEIGHT_PACK_STANDARD
    assert (
        normalize_w4a8_weight_pack("canonical_presplit")
        == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )
    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        normalize_w4a8_weight_pack("bogus_pack")

    assert (
        require_matching_w4a8_weight_pack(
            "canonical_presplit", "canonical_presplit", context="test"
        )
        == "canonical_presplit"
    )
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        require_matching_w4a8_weight_pack(
            "canonical_presplit", "standard", context="test"
        )


def test_compiled_weight_pack_tag_fallback_slotted_stubs():
    """Verify compiled weight_pack tagging never silently degrades on __slots__-only objects."""

    class _SlottedWeakStub:
        __slots__ = ("__weakref__",)

    class _SlottedNoWeakStub:
        __slots__ = ()

    # 1. Normal writable object stores attribute directly.
    normal = SimpleNamespace()
    tag_compiled_w4a8_weight_pack(normal, "standard")
    assert get_compiled_w4a8_weight_pack(normal) == "standard"
    assert normal._b12x_w4a8_weight_pack == "standard"

    # 2. __slots__ with __weakref__ uses weakref registry and cleans up on GC.
    from b12x.moe._shared.kernels.w4a8 import weights as w4a8_weights_mod

    weak_stub = _SlottedWeakStub()
    weak_id = id(weak_stub)
    tag_compiled_w4a8_weight_pack(weak_stub, "standard")
    assert get_compiled_w4a8_weight_pack(weak_stub) == "standard"
    assert weak_id in w4a8_weights_mod._WEAK_COMPILED_WEIGHT_PACKS

    # 3. __slots__ without __weakref__ uses bounded identity registry.
    no_weak_stub = _SlottedNoWeakStub()
    tag_compiled_w4a8_weight_pack(no_weak_stub, "standard")
    assert get_compiled_w4a8_weight_pack(no_weak_stub) == "standard"

    # Both slotted stub variants must fail fast with ValueError in launch_w4a8_compact_micro
    # and MoETinyDecodeKernelBackend.launch on mismatch.
    dummy_t = torch.zeros((4, 5120), dtype=torch.bfloat16)
    dummy_u8 = torch.zeros((4096,), dtype=torch.uint8)
    dummy_ids = torch.zeros((4, 6), dtype=torch.int32)
    dummy_w = torch.ones((4, 6), dtype=torch.float32)
    dummy_s = torch.ones((1,), dtype=torch.float32)
    for stub in (weak_stub, no_weak_stub):
        with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
            launch_w4a8_compact_micro(
                scratch=dummy_u8,
                output=dummy_t,
                a=dummy_t,
                topk_ids=dummy_ids,
                topk_weights=dummy_w,
                w13=dummy_u8,
                w13_scales=dummy_u8,
                w2=dummy_u8,
                w2_scales=dummy_u8,
                alpha1=dummy_s,
                alpha2=dummy_s,
                input_scale=dummy_s,
                down_scale=dummy_s,
                max_tokens=4,
                num_topk=6,
                swiglu_limit=None,
                fast_math=False,
                weight_pack="canonical_presplit",
                _prepared_kernel=stub,
            )
        other = _SlottedNoWeakStub()
        tag_compiled_w4a8_weight_pack(other, "canonical_presplit")
        with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
            MoETinyDecodeKernelBackend.launch(
                stub,
                other,
                x=dummy_t,
                w13_rp=dummy_u8,
                sfb13=dummy_u8,
                inter_fp32=dummy_s,
                w2_rp=dummy_u8,
                sfb2=dummy_u8,
                topk_ids=dummy_ids,
                topk_weights=dummy_w,
                out=dummy_t,
                weight_pack="canonical_presplit",
            )

    del weak_stub
    gc.collect()
    assert weak_id not in w4a8_weights_mod._WEAK_COMPILED_WEIGHT_PACKS


def test_prepared_w4a8_weights_metadata_and_dict_compat():
    t = torch.zeros((1,), dtype=torch.uint8)
    prepared_default = _PreparedW4A8Weights(
        w13_rp=t,
        w13_sfb=t,
        w2_rp=t,
        w2_sfb=t,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=768,
        params_dtype=torch.bfloat16,
    )
    assert prepared_default.weight_pack == W4A8_DEFAULT_WEIGHT_PACK
    assert _w4a8_weight_pack_of(prepared_default) == W4A8_DEFAULT_WEIGHT_PACK

    prepared_std = _PreparedW4A8Weights(
        w13_rp=t,
        w13_sfb=t,
        w2_rp=t,
        w2_sfb=t,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=768,
        params_dtype=torch.bfloat16,
        weight_pack="standard",
    )
    assert _w4a8_weight_pack_of(prepared_std) == "standard"

    dict_payload = {
        "w13_rp": t,
        "w13_sfb": t,
        "w2_rp": t,
        "w2_sfb": t,
        "weight_pack": "standard",
        "n64_repack": False,
    }
    assert _w4a8_weight_pack_of(dict_payload) == "standard"
    normalized = _w4a8_prepared_dict(dict_payload)
    assert normalized["w13_rp"] is t


def test_phase1_and_phase2_weight_pack_contract_and_cache_keys():
    p1_pre = W4A8MaterializedPhase1Kernel(
        activation="silu",
        source_tile_m=128,
        weight_pack="canonical_presplit",
    )
    p1_std = W4A8MaterializedPhase1Kernel(
        activation="silu",
        source_tile_m=128,
        weight_pack="standard",
    )
    assert p1_pre.weight_pack == "canonical_presplit"
    assert p1_pre.canonical_presplit is True
    assert p1_std.weight_pack == "standard"
    assert p1_std.canonical_presplit is False
    assert p1_pre.__cache_key__ != p1_std.__cache_key__
    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        W4A8MaterializedPhase1Kernel(activation="silu", weight_pack="invalid")
    with pytest.raises(ValueError, match="trellis_bits"):
        W4A8MaterializedPhase1Kernel(
            activation="silu", trellis_bits=4, weight_pack="canonical_presplit"
        )

    p2_pre = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        weight_pack="canonical_presplit",
    )
    p2_std = W4A8MaterializedPhase2Kernel(
        source_tile_m=128,
        weight_pack="standard",
    )
    assert p2_pre.weight_pack == "canonical_presplit"
    assert p2_pre.canonical_presplit is True
    assert p2_std.canonical_presplit is False
    assert p2_pre.__cache_key__ != p2_std.__cache_key__
    with pytest.raises(ValueError, match="trellis_bits"):
        W4A8MaterializedPhase2Kernel(
            source_tile_m=128, trellis_bits=4, weight_pack="canonical_presplit"
        )


def test_compact_projection_and_micro_weight_pack_contract_and_fail_fast():
    act = W4A8CompactMicroActivationKernel(768, 384, swiglu_limit=None, fast_math=False)
    for cls, args, kwargs in (
        (W4A8CompactMicroProjectionKernel, (5120, 768, 6), dict(tile_n=128)),
        (
            W4A8CompactMicroProjectionActivationKernel,
            (5120, 768, 6, act),
            dict(),
        ),
        (
            W4A8CompactCoalescedFC1Kernel,
            (5120, 768, 6, 48, act),
            dict(tile_n=128),
        ),
        (W4A8CompactCoalescedFC2Kernel, (5120, 768, 48), dict()),
    ):
        k_pre = cls(*args, weight_pack="canonical_presplit", **kwargs)
        k_std = cls(*args, weight_pack="standard", **kwargs)
        assert k_pre.weight_pack == "canonical_presplit"
        assert k_pre.canonical_presplit is True
        assert k_std.weight_pack == "standard"
        assert k_std.canonical_presplit is False

    direct = _DirectW4A8CompactLaunch(
        max_tokens=4,
        num_topk=6,
        k=5120,
        n=768,
        experts=384,
        input_scale_count=1,
        down_scale_count=1,
        swiglu_limit=None,
        fast_math=False,
        sm_count=188,
        weight_pack="standard",
    )
    assert direct.weight_pack == "standard"
    assert direct.projection.weight_pack == "standard"
    assert direct.phase2.weight_pack == "standard"

    # Fail-fast in launch_w4a8_compact_micro on mismatched _prepared_kernel:
    fake_compiled = SimpleNamespace(_b12x_w4a8_weight_pack="standard")
    dummy_t = torch.zeros((4, 5120), dtype=torch.bfloat16)
    dummy_u8 = torch.zeros((4096,), dtype=torch.uint8)
    dummy_ids = torch.zeros((4, 6), dtype=torch.int32)
    dummy_w = torch.ones((4, 6), dtype=torch.float32)
    dummy_s = torch.ones((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        launch_w4a8_compact_micro(
            scratch=dummy_u8,
            output=dummy_t,
            a=dummy_t,
            topk_ids=dummy_ids,
            topk_weights=dummy_w,
            w13=dummy_u8,
            w13_scales=dummy_u8,
            w2=dummy_u8,
            w2_scales=dummy_u8,
            alpha1=dummy_s,
            alpha2=dummy_s,
            input_scale=dummy_s,
            down_scale=dummy_s,
            max_tokens=4,
            num_topk=6,
            swiglu_limit=None,
            fast_math=False,
            weight_pack="canonical_presplit",
            _prepared_kernel=fake_compiled,
        )


def test_tiny_decode_weight_pack_contract_and_fail_fast():
    td_pre = MoETinyDecodeKernelBackend(weight_pack="canonical_presplit")
    td_std = MoETinyDecodeKernelBackend(weight_pack="standard")
    assert td_pre.canonical_presplit is True
    assert td_std.canonical_presplit is False
    assert td_pre.__cache_key__ != td_std.__cache_key__

    p1 = MoETinyDecodeKernelBackendPhase1(weight_pack="canonical_presplit")
    p2 = MoETinyDecodeKernelBackendPhase2(weight_pack="standard")
    assert p1.weight_pack == "canonical_presplit"
    assert p2.weight_pack == "standard"
    assert (
        p1.__cache_key__
        != MoETinyDecodeKernelBackendPhase1(weight_pack="standard").__cache_key__
    )

    # Fail-fast in MoETinyDecodeKernelBackend.launch when compiled FC1/FC2 disagree
    # or mismatch requested weight_pack:
    dummy = torch.zeros((1,), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
        MoETinyDecodeKernelBackend.launch(
            SimpleNamespace(_b12x_w4a8_weight_pack="standard"),
            SimpleNamespace(_b12x_w4a8_weight_pack="canonical_presplit"),
            x=dummy,
            w13_rp=dummy,
            sfb13=dummy,
            inter_fp32=dummy,
            w2_rp=dummy,
            sfb2=dummy,
            topk_ids=dummy,
            topk_weights=dummy,
            out=dummy,
            weight_pack="canonical_presplit",
        )


def test_dynamic_kernel_and_activation_wrappers_weight_pack_contract():
    # Split-materialized W4A8 kernels (silu / situ) forward weight_pack to phase1 & phase2.
    for cls in (MoEDynamicKernelBackend, MoEDynamicKernelSilu, MoEDynamicKernelSitu):
        k_pre = cls(
            32,
            (64, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            w4a8_weight_pack="canonical_presplit",
        )
        k_std = cls(
            32,
            (64, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            w4a8_weight_pack="standard",
        )
        assert k_pre.w4a8_weight_pack == "canonical_presplit"
        assert k_pre.w4a8_canonical_presplit is True
        assert k_pre.materialized_phase1_kernel.weight_pack == "canonical_presplit"
        assert k_pre.materialized_phase2_kernel.weight_pack == "canonical_presplit"
        assert k_std.w4a8_weight_pack == "standard"
        assert k_std.w4a8_canonical_presplit is False
        assert k_std.materialized_phase1_kernel.weight_pack == "standard"
        assert k_std.materialized_phase2_kernel.weight_pack == "standard"

    # Non-repacked / trellis dynamic kernels reject canonical_presplit eagerly:
    with pytest.raises(ValueError, match="requires repacked non-trellis W4A8"):
        MoEDynamicKernelBackend(
            32,
            (64, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=False,
            w4a8_weight_pack="canonical_presplit",
        )
    with pytest.raises(ValueError, match="requires repacked non-trellis W4A8"):
        MoEDynamicKernelBackend(
            32,
            (64, 128),
            quant_recipe="w4a8_trellis",
            w4a8_repacked=True,
            materialize_intermediate=True,
            trellis_bits=4,
            w4a8_weight_pack="canonical_presplit",
        )

    # Monolithic W4A8 wrappers (relu2 / geglu) accept & propagate w4a8_weight_pack cleanly.
    for cls in (MoEDynamicKernelRelu2, MoEDynamicKernelGeglu):
        k_pre = cls(
            32,
            (32, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=False,
            w4a8_weight_pack="canonical_presplit",
        )
        k_std = cls(
            32,
            (32, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=False,
            w4a8_weight_pack="standard",
        )
        assert k_pre.w4a8_weight_pack == "canonical_presplit"
        assert k_pre.w4a8_canonical_presplit is True
        assert k_std.w4a8_weight_pack == "standard"
        assert k_std.w4a8_canonical_presplit is False

    # SwiGLUOAI is nvfp4-only; verify it still forwards w4a8_weight_pack cleanly.
    oai = MoEDynamicKernelSwiGLUOAI(
        16, (128, 128), quant_recipe="nvfp4", w4a8_weight_pack="standard"
    )
    assert oai.w4a8_weight_pack == "standard"
    assert oai.w4a8_canonical_presplit is False

    # Verify launch policy bit encoding round-trip for dynamic launch op and default invariance:
    policy_default = _encode_dynamic_launch_policy(
        volatile_launch_state=False,
        external_route_plan_requested=False,
        policy_max_active_clusters=-1,
        planned_tile_m=64,
        planned_direct_routing=False,
        w4a8_n64_repacked=False,
    )
    assert _decode_dynamic_w4a8_weight_pack(policy_default) == W4A8_WEIGHT_PACK_STANDARD
    assert (policy_default & (1 << 48)) == 0
    for pack in (W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT, W4A8_WEIGHT_PACK_STANDARD):
        policy = _encode_dynamic_launch_policy(
            volatile_launch_state=False,
            external_route_plan_requested=False,
            policy_max_active_clusters=-1,
            planned_tile_m=64,
            planned_direct_routing=False,
            w4a8_n64_repacked=False,
            w4a8_weight_pack=pack,
        )
        assert _decode_dynamic_w4a8_weight_pack(policy) == pack
        assert bool(policy & (1 << 48)) == (pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT)


def test_compiled_handle_weight_pack_guard_fail_closed_no_getattr_side_effects() -> (
    None
):
    """Unstamped CompiledCuTeProgram / DeferredCuTeKernel fail closed without __getattr__."""
    from b12x._lib.compile_plan import (
        CompiledCuTeProgram,
        DeferredCuTeKernel,
        ProgramKey,
        observe_programs,
    )

    class _SpyExecutable:
        def __getattr__(self, name: str):
            raise AssertionError(f"unexpected __getattr__({name!r}) on executable")

    key_a = ProgramKey("cute", "test.w4a8.compiled", "k1")
    key_b = ProgramKey("cute", "test.w4a8.deferred", "k2")
    unstamped_prog = CompiledCuTeProgram(_SpyExecutable(), key_a)
    unstamped_deferred = DeferredCuTeKernel(key_b, ("test", "k2"))

    def _fail_load():
        raise AssertionError("DeferredCuTeKernel._load() must not be triggered")

    unstamped_deferred._load = _fail_load  # type: ignore[method-assign]

    with observe_programs() as observed:
        assert get_compiled_w4a8_weight_pack(unstamped_prog) is None
        assert get_compiled_w4a8_weight_pack(unstamped_deferred) is None
        with pytest.raises(ValueError, match="missing W4A8 weight_pack metadata"):
            require_compiled_w4a8_weight_pack(
                unstamped_prog, W4A8_WEIGHT_PACK_STANDARD, context="unit"
            )
        with pytest.raises(ValueError, match="missing W4A8 weight_pack metadata"):
            require_compiled_w4a8_weight_pack(
                unstamped_deferred, W4A8_WEIGHT_PACK_STANDARD, context="unit"
            )

        dummy_t = torch.zeros((4, 5120), dtype=torch.bfloat16)
        dummy_u8 = torch.zeros((4096,), dtype=torch.uint8)
        dummy_ids = torch.zeros((4, 6), dtype=torch.int32)
        dummy_w = torch.ones((4, 6), dtype=torch.float32)
        dummy_s = torch.ones((1,), dtype=torch.float32)
        with pytest.raises(ValueError, match="missing W4A8 weight_pack metadata"):
            launch_w4a8_compact_micro(
                scratch=dummy_u8,
                output=dummy_t,
                a=dummy_t,
                topk_ids=dummy_ids,
                topk_weights=dummy_w,
                w13=dummy_u8,
                w13_scales=dummy_u8,
                w2=dummy_u8,
                w2_scales=dummy_u8,
                alpha1=dummy_s,
                alpha2=dummy_s,
                input_scale=dummy_s,
                down_scale=dummy_s,
                max_tokens=4,
                num_topk=6,
                swiglu_limit=None,
                fast_math=False,
                weight_pack=W4A8_WEIGHT_PACK_STANDARD,
                _prepared_kernel=unstamped_deferred,
            )

        dummy = torch.zeros((1,), dtype=torch.bfloat16)
        for wp in (None, W4A8_WEIGHT_PACK_STANDARD):
            with pytest.raises(ValueError, match="missing W4A8 weight_pack metadata"):
                MoETinyDecodeKernelBackend.launch(
                    unstamped_deferred,
                    unstamped_prog,
                    x=dummy,
                    w13_rp=dummy,
                    sfb13=dummy,
                    inter_fp32=dummy,
                    w2_rp=dummy,
                    sfb2=dummy,
                    topk_ids=dummy,
                    topk_weights=dummy,
                    out=dummy,
                    weight_pack=wp,
                )

        # Stamped DeferredCuTeKernel enforces matching without triggering _load().
        tag_compiled_w4a8_weight_pack(unstamped_deferred, W4A8_WEIGHT_PACK_STANDARD)
        assert (
            require_compiled_w4a8_weight_pack(
                unstamped_deferred, W4A8_WEIGHT_PACK_STANDARD, context="unit"
            )
            == W4A8_WEIGHT_PACK_STANDARD
        )
        with pytest.raises(ValueError, match="W4A8 weight_pack mismatch"):
            require_compiled_w4a8_weight_pack(
                unstamped_deferred,
                W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
                context="unit",
            )
    assert observed == set()


def test_non_w4a8_preparation_rejects_canonical_presplit() -> None:
    """prepare_b12x_fp4_moe_weights and fused_moe.prepare_weights fail fast on non-W4A8."""
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._impl import (
        plan_b12x_fp4_moe_weights,
        prepare_b12x_fp4_moe_weights,
    )

    nvfp4_plan = plan_b12x_fp4_moe_weights(
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        quant_modes=("nvfp4",),
        activation="silu",
        params_dtype=torch.bfloat16,
        source_format="modelopt_nvfp4",
    )
    with pytest.raises(ValueError, match="only supported for W4A8 QMMA-repacked"):
        prepare_b12x_fp4_moe_weights(
            plan=nvfp4_plan,
            params_dtype=torch.bfloat16,
            w4a8_weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )
    with pytest.raises(ValueError, match="unsupported W4A8 weight_pack"):
        prepare_b12x_fp4_moe_weights(
            plan=nvfp4_plan,
            params_dtype=torch.bfloat16,
            w4a8_weight_pack="bogus",
        )

    a16_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32,
            w13_layout=fused_moe.W13Layout.W13,
        ),
        activation=fused_moe.ActivationSpec(
            nonlinearity="silu",
            mode=fused_moe.ActivationMode.A16,
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=4,
            hidden_size=256,
            intermediate_size=256,
        ),
    )
    dummy = torch.zeros((4, 256, 128), dtype=torch.uint8)
    with pytest.raises(ValueError, match="only supported for W4A8 QMMA-repacked"):
        fused_moe.prepare_weights(
            plan=a16_plan,
            weights=fused_moe.PackedWeights(
                w13=torch.zeros((4, 512, 128), dtype=torch.uint8),
                w2=dummy,
                w13_block_scales=torch.ones((4, 512, 8), dtype=torch.uint8),
                w2_block_scales=torch.ones((4, 256, 8), dtype=torch.uint8),
                w13_global_scales=torch.ones((4,), dtype=torch.float32),
                w2_global_scales=torch.ones((4,), dtype=torch.float32),
            ),
            w4a8_weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )


def test_preparation_lifecycle_weight_pack_cpu_contracts() -> None:
    """Verify fused_moe preparation contracts for weight_pack."""
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._preparation import _weight_payload

    # 1. fused_moe _weight_payload omits default 'standard' and includes 'canonical_presplit'.
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(
            format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32,
            w13_layout=fused_moe.W13Layout.W13,
        ),
        activation=fused_moe.ActivationSpec(
            nonlinearity="silu",
            mode=fused_moe.ActivationMode.A8,
            io_dtype=torch.bfloat16,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=8,
            hidden_size=512,
            intermediate_size=256,
        ),
    )
    stub_std = SimpleNamespace(plan=wplan, w4a8_weight_pack=W4A8_WEIGHT_PACK_STANDARD)
    stub_pre = SimpleNamespace(
        plan=wplan, w4a8_weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )
    payload_std = _weight_payload(stub_std)  # type: ignore[arg-type]
    payload_pre = _weight_payload(stub_pre)  # type: ignore[arg-type]
    assert "w4a8_weight_pack" not in payload_std
    assert payload_pre["w4a8_weight_pack"] == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT


def test_zero_env_var_and_wave_identifier_hygiene():
    """Verify zero new B12X_*/FLARE_* env vars and zero wave-numbered identifiers."""
    root = Path(__file__).resolve().parents[4] / "flashinfer/experimental/b12x"
    checked = [
        root / "_lib/intrinsics/mma.py",
        root / "moe/_shared/kernels/w4a8/weights.py",
        root / "moe/_shared/kernels/w4a8_phase1.py",
        root / "moe/_shared/kernels/w4a8_phase2.py",
        root / "moe/_shared/kernels/w4a8_compact_projection.py",
        root / "moe/_shared/kernels/w4a8_compact_micro.py",
        root / "moe/_shared/kernels/tiny_decode.py",
    ]
    env_re = re.compile(r"\b(?:B12X|FLARE)_[A-Z0-9_]*PREPACK[A-Z0-9_]*\b")
    wave_re = re.compile(r"\b(?:wave\d+|w3[3-9]|w40)\b", re.IGNORECASE)
    for path in checked:
        text = path.read_text(encoding="utf-8")
        assert not env_re.search(text), f"forbidden prepack env var in {path}"
        assert not wave_re.search(text), f"forbidden wave identifier in {path}"


# -----------------------------------------------------------------------------
# 3. SM120 GPU Numerical Parity (standard vs canonical_presplit)
# -----------------------------------------------------------------------------


def _make_mxfp4_pair(
    device: torch.device,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13_raw = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=torch.uint8,
        generator=gen,
    ).to(device)
    w2_raw = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        generator=gen,
    ).to(device)
    # Valid finite UE8M0 exponents around 1.0 (123..129) so outputs are well-conditioned.
    w13_sf = torch.randint(
        123,
        130,
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        dtype=torch.uint8,
        generator=gen,
    ).to(device)
    w2_sf = torch.randint(
        123,
        130,
        (num_experts, hidden_size, intermediate_size // 32),
        dtype=torch.uint8,
        generator=gen,
    ).to(device)
    return w13_raw, w13_sf, w2_raw, w2_sf


def test_gpu_triton_repack_canonical_presplit_matches_cpu() -> None:
    """Verify Triton CUDA in-place repackers match CPU canonical_presplit bit-for-bit."""
    from b12x.moe.fused_moe._impl import _logical_weight_to_w4a8_n64_inplace
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    gen = torch.Generator(device="cpu").manual_seed(202612)

    # 1. N256/K128 repacker (plain + rotated aligned + real has_tail=True gated half-tail).
    w_raw = torch.randint(0, 256, (2, 512, 128), dtype=torch.uint8, generator=gen)
    w_sf = torch.randint(120, 132, (2, 512, 8), dtype=torch.uint8, generator=gen)
    cpu_std, _ = repack_w4a8_weights(w_raw, w_sf, weight_pack=W4A8_WEIGHT_PACK_STANDARD)
    cpu_pre, _ = repack_w4a8_weights(
        w_raw, w_sf, weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )
    gpu_std = _logical_weight_to_w4a8_rp_inplace(
        w_raw.to(device), size_k=256, size_n=512, weight_pack=W4A8_WEIGHT_PACK_STANDARD
    )
    gpu_pre = _logical_weight_to_w4a8_rp_inplace(
        w_raw.to(device),
        size_k=256,
        size_n=512,
        weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    )
    assert torch.equal(gpu_std.view(torch.int32).cpu().reshape(-1), cpu_std.reshape(-1))
    assert torch.equal(gpu_pre.view(torch.int32).cpu().reshape(-1), cpu_pre.reshape(-1))

    # Rotated tile-aligned gated layout (has_tail=False):
    gpu_gu_std = (
        _logical_weight_to_w4a8_rp_inplace(
            w_raw.to(device),
            size_k=256,
            size_n=512,
            row_rotation=256,
            gated_half_rows=256,
            weight_pack=W4A8_WEIGHT_PACK_STANDARD,
        )
        .view(torch.int32)
        .cpu()
        .reshape(2, 2, 2, 4, 8, 8, 4, 4)
    )
    gpu_gu_pre = (
        _logical_weight_to_w4a8_rp_inplace(
            w_raw.to(device),
            size_k=256,
            size_n=512,
            row_rotation=256,
            gated_half_rows=256,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )
        .view(torch.int32)
        .cpu()
        .reshape(2, 2, 2, 4, 8, 8, 4, 4)
    )
    assert torch.equal(
        apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(gpu_gu_std)),
        gpu_gu_pre,
    )

    # Real ceil-tiled gated half-tail layout (has_tail=True, half_rows=352 -> half_rows_pad=384):
    w_tail = torch.randint(0, 256, (2, 704, 2048), dtype=torch.uint8, generator=gen)
    gpu_tail_std = (
        _logical_weight_to_w4a8_rp_inplace(
            w_tail.to(device),
            size_k=4096,
            size_n=704,
            row_rotation=352,
            gated_half_rows=352,
            weight_pack=W4A8_WEIGHT_PACK_STANDARD,
        )
        .view(torch.int32)
        .cpu()
        .reshape(2, 3, 32, 4, 8, 8, 4, 4)
    )
    gpu_tail_pre = (
        _logical_weight_to_w4a8_rp_inplace(
            w_tail.to(device),
            size_k=4096,
            size_n=704,
            row_rotation=352,
            gated_half_rows=352,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )
        .view(torch.int32)
        .cpu()
        .reshape(2, 3, 32, 4, 8, 8, 4, 4)
    )
    assert not torch.equal(gpu_tail_std, gpu_tail_pre)
    assert torch.equal(
        apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(gpu_tail_std)),
        gpu_tail_pre,
    )

    # 2. N64 compact repacker (N=192, K=256, group_rows=192 for gated W13=384):
    w_n64 = torch.randint(0, 256, (2, 384, 128), dtype=torch.uint8, generator=gen)
    gpu_n64_std = (
        _logical_weight_to_w4a8_n64_inplace(
            w_n64.to(device),
            size_k=256,
            size_n=384,
            row_rotation=192,
            group_rows=192,
            weight_pack=W4A8_WEIGHT_PACK_STANDARD,
        )
        .view(torch.int32)
        .cpu()
        .reshape(-1, 4, 4)
    )
    gpu_n64_pre = (
        _logical_weight_to_w4a8_n64_inplace(
            w_n64.to(device),
            size_k=256,
            size_n=384,
            row_rotation=192,
            group_rows=192,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )
        .view(torch.int32)
        .cpu()
        .reshape(-1, 4, 4)
    )
    assert torch.equal(
        apply_w4a8_nibble_split_u32(apply_w4a8_canonical_lane_u32(gpu_n64_std)),
        gpu_n64_pre,
    )


def test_gpu_tiny_decode_and_compact_micro_canonical_presplit_parity() -> None:
    """Verify bit-exact GPU parity (standard vs canonical_presplit) on tiny_decode & compact_micro."""
    from b12x.moe._shared.kernels.w4a8_compact_micro import micro_scratch_nbytes
    from b12x.moe.fused_moe._impl import (
        _get_tiny_decode_kernel,
        _prepare_w4a8_from_e8m0_source,
    )
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()

    # 1. Tiny-decode parity (M=2, E=8, K=512, N=256, top_k=2)
    E, M, K, N, top_k = 8, 2, 512, 256, 2
    w13_raw, w13_sf, w2_raw, w2_sf = _make_mxfp4_pair(
        device, num_experts=E, hidden_size=K, intermediate_size=N, seed=4101
    )
    ones = torch.ones((E,), dtype=torch.float32, device=device)
    gen = torch.Generator(device="cpu").manual_seed(4102)
    x = (torch.randn((M, K), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.tensor([[0, 3], [2, 7]], dtype=torch.int32, device=device)
    topk_weights = torch.tensor(
        [[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32, device=device
    )

    tiny_outs: dict[str, torch.Tensor] = {}
    for pack in (W4A8_WEIGHT_PACK_STANDARD, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT):
        prep = _prepare_w4a8_from_e8m0_source(
            w1_fp4=w13_raw.clone(),
            w1_blockscale=w13_sf.view(torch.float8_e8m0fnu).clone(),
            w1_global_scale=ones,
            w2_fp4=w2_raw.clone(),
            w2_blockscale=w2_sf.view(torch.float8_e8m0fnu).clone(),
            w2_global_scale=ones,
            activation="silu",
            params_dtype=torch.bfloat16,
            source_format="fp4_e8m0_k32",
            w13_layout="w13",
            n64_repack=False,
            weight_pack=pack,
        )
        fc1, fc2 = _get_tiny_decode_kernel(
            E,
            M,
            K,
            N,
            top_k,
            device=device,
            topk_ids_dtype=torch.int32,
            weight_pack=pack,
        )
        inter = torch.empty((M * top_k * 2 * N,), dtype=torch.float32, device=device)
        out = torch.zeros((M, K), dtype=torch.bfloat16, device=device)
        MoETinyDecodeKernelBackend.launch(
            fc1,
            fc2,
            x=x.reshape(-1),
            w13_rp=prep.w13_rp.view(torch.uint8).reshape(-1),
            sfb13=prep.w13_sfb.view(torch.uint8).reshape(-1),
            inter_fp32=inter,
            w2_rp=prep.w2_rp.view(torch.uint8).reshape(-1),
            sfb2=prep.w2_sfb.view(torch.uint8).reshape(-1),
            topk_ids=topk_ids.reshape(-1),
            topk_weights=topk_weights.reshape(-1),
            out=out.reshape(-1),
            weight_pack=pack,
        )
        tiny_outs[pack] = out

    assert tiny_outs[W4A8_WEIGHT_PACK_STANDARD].ne(0).any()
    assert torch.equal(
        tiny_outs[W4A8_WEIGHT_PACK_STANDARD],
        tiny_outs[W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT],
    )

    # 2. Compact micro N64 parity (both direct M=4 and coalesced M=16, N=192)
    N64 = 192
    w13_n64, w13_sf_n64, w2_n64, w2_sf_n64 = _make_mxfp4_pair(
        device, num_experts=E, hidden_size=K, intermediate_size=N64, seed=4103
    )
    unit = torch.ones((1,), dtype=torch.float32, device=device)
    for m_tok, coalesced in ((4, False), (16, True)):
        xm = (torch.randn((m_tok, K), generator=gen) * 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        ids_m = torch.stack(
            [torch.randperm(E, generator=gen)[:top_k] for _ in range(m_tok)]
        ).to(device=device, dtype=torch.int32)
        w_m = torch.full(
            (m_tok, top_k), 1.0 / top_k, dtype=torch.float32, device=device
        )
        scratch = torch.empty(
            (micro_scratch_nbytes(m_tok, K, N64, top_k),),
            dtype=torch.uint8,
            device=device,
        )
        compact_outs: dict[str, torch.Tensor] = {}
        for pack in (W4A8_WEIGHT_PACK_STANDARD, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT):
            prep = _prepare_w4a8_from_e8m0_source(
                w1_fp4=w13_n64.clone(),
                w1_blockscale=w13_sf_n64.view(torch.float8_e8m0fnu).clone(),
                w1_global_scale=ones,
                w2_fp4=w2_n64.clone(),
                w2_blockscale=w2_sf_n64.view(torch.float8_e8m0fnu).clone(),
                w2_global_scale=ones,
                activation="silu",
                params_dtype=torch.bfloat16,
                source_format="fp4_e8m0_k32",
                w13_layout="w13",
                n64_repack=True,
                weight_pack=pack,
            )
            out = torch.zeros((m_tok, K), dtype=torch.bfloat16, device=device)
            launch_w4a8_compact_micro(
                scratch=scratch,
                output=out,
                a=xm,
                topk_ids=ids_m,
                topk_weights=w_m,
                w13=prep.w13_rp.view(torch.uint8),
                w13_scales=prep.w13_sfb.view(torch.uint8),
                w2=prep.w2_rp.view(torch.uint8),
                w2_scales=prep.w2_sfb.view(torch.uint8),
                alpha1=ones,
                alpha2=ones,
                input_scale=unit,
                down_scale=unit,
                max_tokens=m_tok,
                num_topk=top_k,
                swiglu_limit=10.0,
                fast_math=False,
                coalesced=coalesced,
                weight_pack=pack,
            )
            compact_outs[pack] = out

        assert compact_outs[W4A8_WEIGHT_PACK_STANDARD].ne(0).any()
        assert torch.equal(
            compact_outs[W4A8_WEIGHT_PACK_STANDARD],
            compact_outs[W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT],
        )


def test_gpu_dynamic_moe_canonical_presplit_parity() -> None:
    """Verify bit-exact GPU parity (standard vs canonical_presplit) on dynamic W4A8 MoE."""
    from b12x.moe.fused_moe._impl import (
        allocate_tp_moe_workspace_pool,
        b12x_moe_fp4,
        build_tp_moe_fp4_binding,
        plan_b12x_fp4_moe_weights,
        prepare_b12x_fp4_moe_weights,
    )
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    E, K, N, top_k = 8, 512, 256, 2
    w13_raw, w13_sf, w2_raw, w2_sf = _make_mxfp4_pair(
        device, num_experts=E, hidden_size=K, intermediate_size=N, seed=4201
    )
    ones_e = torch.ones((E,), dtype=torch.float32, device=device)
    unit = torch.ones((1,), dtype=torch.float32, device=device)
    wplan = plan_b12x_fp4_moe_weights(
        num_experts=E,
        hidden_size=K,
        intermediate_size=N,
        quant_modes=("w4a8_mx",),
        activation="silu",
        params_dtype=torch.bfloat16,
        source_format="fp4_e8m0_k32",
        w13_layout="w13",
    )
    prepared_by_pack = {
        pack: prepare_b12x_fp4_moe_weights(
            plan=wplan,
            params_dtype=torch.bfloat16,
            w1_fp4=w13_raw.clone(),
            w1_blockscale=w13_sf.view(torch.float8_e8m0fnu).clone(),
            w1_global_scale=ones_e,
            w2_fp4=w2_raw.clone(),
            w2_blockscale=w2_sf.view(torch.float8_e8m0fnu).clone(),
            w2_global_scale=ones_e,
            a1_gscale=unit,
            a2_gscale=unit,
            w4a8_weight_pack=pack,
        )
        for pack in (W4A8_WEIGHT_PACK_STANDARD, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT)
    }
    assert (
        prepared_by_pack[W4A8_WEIGHT_PACK_STANDARD].w4a8_weight_pack
        == W4A8_WEIGHT_PACK_STANDARD
    )
    assert (
        prepared_by_pack[W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT].w4a8_weight_pack
        == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    )

    gen = torch.Generator(device="cpu").manual_seed(4202)
    # Exercise both monolithic (tile_m=32, M=16) and split-materialized prefill (tile_m=128, M=128).
    for m_tok, tile_m in ((16, 32), (128, 128)):
        x = (torch.randn((m_tok, K), generator=gen) * 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        topk_ids = torch.stack(
            [torch.randperm(E, generator=gen)[:top_k] for _ in range(m_tok)]
        ).to(device=device, dtype=torch.int32)
        topk_weights = torch.full(
            (m_tok, top_k), 1.0 / top_k, dtype=torch.float32, device=device
        )
        decode_cfg = MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
        )
        pool = allocate_tp_moe_workspace_pool()
        outs: dict[str, torch.Tensor] = {}
        for pack, weights in prepared_by_pack.items():
            out = torch.zeros((m_tok, K), dtype=torch.bfloat16, device=device)
            binding = build_tp_moe_fp4_binding(
                scratch=pool,
                a=x,
                experts=weights,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out,
                quant_mode="w4a8_mx",
                decode_config=decode_cfg,
                input_scales_static=True,
            )
            b12x_moe_fp4(binding=binding)
            outs[pack] = out

        assert outs[W4A8_WEIGHT_PACK_STANDARD].ne(0).any()
        assert torch.equal(
            outs[W4A8_WEIGHT_PACK_STANDARD],
            outs[W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT],
        )


def test_gpu_packed_w4a16_to_w4a8_rp_canonical_presplit() -> None:
    """Verify _packed_w4a16_weight_to_w4a8_rp_inplace bit-exact parity (CPU == GPU & transform)."""
    from b12x.moe.fused_moe._impl import (
        _packed_w4a16_weight_to_w4a8_rp_inplace,
        _w4a16_packed_weight_shape,
    )
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    E, size_k, size_n = 2, 256, 512
    packed_shape = _w4a16_packed_weight_shape(size_k, size_n)
    gen = torch.Generator(device="cpu").manual_seed(202613)
    packed_cpu = _u32_to_i32_tensor(
        torch.randint(0, 1 << 32, (E, *packed_shape), dtype=torch.int64, generator=gen)
    )

    for row_rotation in (None, 256):
        cpu_std = _packed_w4a16_weight_to_w4a8_rp_inplace(
            packed_cpu.clone(),
            size_k=size_k,
            size_n=size_n,
            row_rotation=row_rotation,
            weight_pack=W4A8_WEIGHT_PACK_STANDARD,
        )
        cpu_pre = _packed_w4a16_weight_to_w4a8_rp_inplace(
            packed_cpu.clone(),
            size_k=size_k,
            size_n=size_n,
            row_rotation=row_rotation,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        )
        gpu_std = _packed_w4a16_weight_to_w4a8_rp_inplace(
            packed_cpu.to(device),
            size_k=size_k,
            size_n=size_n,
            row_rotation=row_rotation,
            weight_pack=W4A8_WEIGHT_PACK_STANDARD,
        ).cpu()
        gpu_pre = _packed_w4a16_weight_to_w4a8_rp_inplace(
            packed_cpu.to(device),
            size_k=size_k,
            size_n=size_n,
            row_rotation=row_rotation,
            weight_pack=W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
        ).cpu()
        assert torch.equal(gpu_std, cpu_std)
        assert torch.equal(gpu_pre, cpu_pre)
        assert not torch.equal(gpu_std, gpu_pre)
        n_tiles = size_n // 256
        k_tiles = size_k // 128
        transformed = apply_w4a8_nibble_split_u32(
            apply_w4a8_canonical_lane_u32(
                gpu_std.reshape(E, n_tiles, k_tiles, 4, 8, 8, 4, 4)
            )
        ).reshape_as(gpu_pre)
        assert torch.equal(transformed, gpu_pre)


def test_gpu_preparation_session_fused_moe_canonical_presplit() -> None:
    """Verify full PreparationSession lifecycle for fused_moe (compact micro + dynamic)."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.preparation.types import require_prepared
    from b12x.testing.reference.helpers import require_b12x

    device = require_b12x()
    cap = torch.cuda.get_device_capability(device)
    if cap != (12, 0):
        pytest.skip(f"requires SM120, got {cap}")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    if sm_count < 160:
        pytest.skip(f"requires >= 160 SMs, got {sm_count}")

    # Prepared fused_moe compact W4A8 micro (I=576, n % 128 == 64) + dynamic (I=768).
    gen = torch.Generator(device="cpu").manual_seed(4401)
    for inter, m_tok, cfg in (
        (
            576,
            4,
            MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
            ),
        ),
        (
            768,
            16,
            MoeDecodeConfig(
                backend="dynamic",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=32,
                dynamic_route_mode="grouped",
            ),
        ),
    ):
        E, K, top_k = 16, 1024, 4
        w13_raw, w13_sf, w2_raw, w2_sf = _make_mxfp4_pair(
            device,
            num_experts=E,
            hidden_size=K,
            intermediate_size=inter,
            seed=4410 + inter,
        )
        ones_e = torch.ones((E,), dtype=torch.float32, device=device)
        wplan = fused_moe.plan_weights(
            source=fused_moe.PackedSource(
                format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32,
                w13_layout=fused_moe.W13Layout.W13,
            ),
            activation=fused_moe.ActivationSpec(
                nonlinearity="silu",
                mode=fused_moe.ActivationMode.A8,
                io_dtype=torch.bfloat16,
            ),
            geometry=fused_moe.MoEGeometry(
                num_experts=E,
                hidden_size=K,
                intermediate_size=inter,
            ),
        )
        experts_by_pack = {
            pack: fused_moe.prepare_weights(
                plan=wplan,
                weights=fused_moe.PackedWeights(
                    w13=w13_raw.clone(),
                    w2=w2_raw.clone(),
                    w13_block_scales=w13_sf.view(torch.float8_e8m0fnu).clone(),
                    w2_block_scales=w2_sf.view(torch.float8_e8m0fnu).clone(),
                    w13_global_scales=ones_e,
                    w2_global_scales=ones_e,
                    input_scale=ones_e,
                    intermediate_scale=ones_e,
                ),
                w4a8_weight_pack=pack,
            )
            for pack in (W4A8_WEIGHT_PACK_STANDARD, W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT)
        }
        assert (
            experts_by_pack[W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT].w4a8_weight_pack
            == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        )
        capacity = fused_moe.ExecutionCapacity(max_tokens=m_tok, top_k=top_k)
        plans = {
            pack: fused_moe.plan_execution(
                experts=experts,
                capacity=capacity,
                routing=fused_moe.RoutingSpec(deterministic_output=True),
                override=cfg,
            )
            for pack, experts in experts_by_pack.items()
        }
        assert (
            plans[W4A8_WEIGHT_PACK_STANDARD].invocation
            != plans[W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT].invocation
        )
        x = (torch.randn((m_tok, K), generator=gen) * 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        topk_ids = torch.stack(
            [torch.randperm(E, generator=gen)[:top_k] for _ in range(m_tok)]
        ).to(device=device, dtype=torch.int32)
        topk_weights = torch.full(
            (m_tok, top_k), 1.0 / top_k, dtype=torch.float32, device=device
        )

        def _make_moe_req(pack: str, plan, experts):
            def _prep(state):
                sc = tuple(
                    torch.empty(s.shape, dtype=s.dtype, device=s.device)
                    for s in state.scratch.scratch_specs()
                )
                out_tmp = torch.zeros((m_tok, K), dtype=torch.bfloat16, device=device)
                b = state.bind(
                    scratch=sc,
                    a=x,
                    experts=experts,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    output=out_tmp,
                )
                return PreparedCall(
                    run=lambda: state.run(b),
                    owners=(*sc, out_tmp),
                )

            return plan.request(name=f"moe_{inter}_{pack}", prepare_call=_prep)

        outs: dict[str, torch.Tensor] = {}
        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as session:
            session.prepare(
                tuple(
                    _make_moe_req(pack, plan, experts_by_pack[pack])
                    for pack, plan in plans.items()
                )
            )
            with kernel_resolution_guard(f"test_prepared_moe_{inter}"):
                for pack, plan in plans.items():
                    st = require_prepared(plan, "moe.decode")
                    sc = tuple(
                        torch.empty(s.shape, dtype=s.dtype, device=s.device)
                        for s in st.scratch.scratch_specs()
                    )
                    out = torch.zeros((m_tok, K), dtype=torch.bfloat16, device=device)
                    binding = fused_moe.bind(
                        plan,
                        scratch=sc,
                        a=x,
                        experts=experts_by_pack[pack],
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        output=out,
                    )
                    fused_moe.run(binding=binding)
                    torch.cuda.synchronize(device)
                    outs[pack] = out
        assert outs[W4A8_WEIGHT_PACK_STANDARD].ne(0).any()
        assert torch.equal(
            outs[W4A8_WEIGHT_PACK_STANDARD],
            outs[W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT],
        ), f"PreparationSession fused_moe inter={inter} mismatch"
