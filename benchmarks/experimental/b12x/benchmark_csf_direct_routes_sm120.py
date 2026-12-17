#!/usr/bin/env python3
"""Reproducible SM120 untuned CUDA-graph benchmark for CSF direct_routes vs bitmap_routes."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from b12x._lib.quant.csf_blocks import (
    Nvfp4CompactBlockPlane,
    upload_csf_block_payload,
)
from b12x._lib.quant.csf_blocks_tuning import (
    CsfExpansionConfig,
    _uses_presence,
    plan_csf_block_expansion,
)
from b12x._lib.quant.csf_blocks_tuning import CsfExpansionQuery
from b12x.loader._csf_blocks import export_csf_blocks
from b12x.preparation import PreparationSession, PreparedCall


def _bench_cuda_graph(
    fn,
    device: torch.device,
    *,
    warm_reps: int = 40,
    warm_trials: int = 25,
    cold_iters: int = 60,
    flush_bytes: int = 256 << 20,
) -> tuple[float, float]:
    for _ in range(8):
        fn()
    torch.cuda.synchronize()

    g_single = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_single):
        fn()

    g_batch = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_batch):
        for _ in range(warm_reps):
            fn()
    torch.cuda.synchronize()

    for _ in range(4):
        g_batch.replay()
    torch.cuda.synchronize()
    warm = []
    for _ in range(warm_trials):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g_batch.replay()
        ev1.record()
        ev1.synchronize()
        warm.append((ev0.elapsed_time(ev1) * 1000.0) / warm_reps)
    warm.sort()

    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.int32, device=device)
    for _ in range(6):
        flush_buf.zero_()
        g_single.replay()
    torch.cuda.synchronize()
    cold = []
    for _ in range(cold_iters):
        flush_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g_single.replay()
        ev1.record()
        ev1.synchronize()
        cold.append(ev0.elapsed_time(ev1) * 1000.0)
    cold.sort()
    g_single.reset()
    g_batch.reset()
    return warm[len(warm) // 2], cold[len(cold) // 2]


def _make_plane(
    num_experts: int,
    rows: int,
    cols: int,
    quantization: str,
    seed: int,
    device: torch.device,
) -> Nvfp4CompactBlockPlane:
    rng = np.random.default_rng(seed)
    planes = []
    for _ in range(num_experts):
        if quantization == "mxfp4":
            bases = rng.integers(121, 126, rows, dtype=np.uint8)
            bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
            selectors = np.packbits(bits, axis=1, bitorder="little")
            positions = np.arange(0, rows * cols, 97, dtype=np.uint32)
            values = rng.integers(119, 127, len(positions), dtype=np.uint32)
            fixed = torch.from_numpy(
                np.concatenate(
                    (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), 1
                )
            )
            exc = torch.from_numpy(positions | (values << 24))
            planes.append(
                export_csf_blocks(
                    fixed, exc, rows=rows, columns=cols, quantization="mxfp4"
                )
            )
        else:
            bases = rng.integers(64, 96, rows, dtype=np.uint8)
            nibs = rng.integers(0, 16, (rows, cols), dtype=np.uint8)
            if cols % 2:
                nibs = np.pad(nibs, ((0, 0), (0, 1)))
            packed = (nibs[:, 0::2] | (nibs[:, 1::2] << 4)).astype(np.uint8)
            positions = np.arange(0, rows * cols, 211, dtype=np.uint32)
            values = rng.integers(32, 120, len(positions), dtype=np.uint32)
            fixed = torch.from_numpy(
                np.concatenate(
                    (bases.reshape(-1, 16), packed.reshape(rows // 16, -1)), 1
                )
            )
            exc = torch.from_numpy(positions | (values << 24))
            planes.append(
                export_csf_blocks(
                    fixed, exc, rows=rows, columns=cols, quantization="nvfp4"
                )
            )
    payload = upload_csf_block_payload(
        tuple(planes), device, native_codes=True, group_record_bytes=3
    )
    return Nvfp4CompactBlockPlane(payload)


def _measure_plan(
    device: torch.device,
    p13: Nvfp4CompactBlockPlane,
    p2: Nvfp4CompactBlockPlane,
    o13: torch.Tensor,
    o2: torch.Tensor,
    ids: torch.Tensor,
    active: torch.Tensor,
    *,
    override: CsfExpansionConfig | None,
    warm_reps: int,
    warm_trials: int,
    cold_iters: int,
    flush_bytes: int,
):
    plan = plan_csf_block_expansion(
        p13, p2, routes=ids.numel(), ids_dtype=ids.dtype, override=override
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prep(state):
            binding = state.bind(ids=ids, out13=o13, out2=o2, scratch=active)
            return PreparedCall(run=binding.run, owners=(binding,))

        session.prepare((plan.request(name="csf", prepare_call=prep),))
        cfg = plan.selection.config
        session.freeze()
        binding = plan.prepared.state.bind(ids=ids, out13=o13, out2=o2, scratch=active)
        o13.fill_(0xD3)
        o2.fill_(0xD3)
        active.fill_(42)
        binding.run()
        torch.cuda.synchronize()
        uniq = torch.unique(ids)
        snap13 = o13[uniq].clone()
        snap2 = o2[uniq].clone()
        warm_us, cold_us = _bench_cuda_graph(
            binding.run,
            device,
            warm_reps=warm_reps,
            warm_trials=warm_trials,
            cold_iters=cold_iters,
            flush_bytes=flush_bytes,
        )
        return cfg, warm_us, cold_us, snap13, snap2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quantization", choices=("mxfp4", "nvfp4", "both"), default="both"
    )
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument(
        "--intermediates",
        type=str,
        default=None,
        help="Comma-separated intermediate sizes (default: 576 for mxfp4; 576,1152 for nvfp4).",
    )
    parser.add_argument("--routes", type=str, default="8,16,32,64,96,128,192,256")
    parser.add_argument("--warm-reps", type=int, default=40)
    parser.add_argument("--warm-trials", type=int, default=25)
    parser.add_argument("--cold-iters", type=int, default=60)
    parser.add_argument("--flush-mb", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = device.index
    cc = torch.cuda.get_device_capability(ordinal)
    print(f"Device: {torch.cuda.get_device_name(ordinal)} (cc={cc})")
    if cc != (12, 0):
        raise SystemExit(
            f"This benchmark compares SM120 direct_routes defaults; found cc={cc}."
        )
    quants = ("mxfp4", "nvfp4") if args.quantization == "both" else (args.quantization,)
    user_intermediates = (
        [int(x) for x in args.intermediates.split(",") if x.strip()]
        if args.intermediates is not None
        else None
    )
    route_list = [int(x) for x in args.routes.split(",") if x.strip()]
    flush_bytes = args.flush_mb << 20

    for quant in quants:
        scale_group = 32 if quant == "mxfp4" else 16
        if args.hidden % scale_group != 0:
            raise ValueError(
                f"hidden ({args.hidden}) must be a multiple of {scale_group} for {quant}"
            )
        intermediates = (
            user_intermediates
            if user_intermediates is not None
            else ([576] if quant == "mxfp4" else [576, 1152])
        )
        for inter in intermediates:
            if inter % scale_group != 0:
                raise ValueError(
                    f"intermediate ({inter}) must be a multiple of {scale_group} for {quant}"
                )
            print(
                f"\n=== {quant.upper()} E={args.experts} H={args.hidden} I={inter} ==="
            )
            print(
                f"{'Routes':>6} {'Mode (base->def)':<18} {'Warm (us)':>22} "
                f"{'W-Spd':>7} {'Cold (us)':>22} {'C-Spd':>7}"
            )
            p13 = _make_plane(
                args.experts,
                2 * inter,
                args.hidden // scale_group,
                quant,
                7001 + inter,
                device,
            )
            p2 = _make_plane(
                args.experts,
                args.hidden,
                inter // scale_group,
                quant,
                7002 + inter,
                device,
            )
            o13 = torch.empty(
                (p13.num_experts, p13.rows, p13.columns),
                dtype=torch.uint8,
                device=device,
            )
            o2 = torch.empty(
                (p2.num_experts, p2.rows, p2.columns),
                dtype=torch.uint8,
                device=device,
            )
            active = torch.empty((args.experts,), dtype=torch.int32, device=device)

            for routes in route_list:
                gen = torch.Generator(device=device).manual_seed(9101 + routes)
                ids = torch.randint(
                    0,
                    args.experts,
                    (routes,),
                    dtype=torch.int32,
                    device=device,
                    generator=gen,
                )
                query = CsfExpansionQuery(
                    p13.geometry[:7] + p13.geometry[9:],
                    p2.geometry[:7] + p2.geometry[9:],
                    routes,
                    "int32",
                )
                uses_presence = _uses_presence(query)
                baseline_override = CsfExpansionConfig(
                    groups_per_task=8,
                    shared_exceptions=False,
                    bitmap_routes=uses_presence,
                    direct_routes=False,
                )
                cfg0, w0, c0, s13_0, s2_0 = _measure_plan(
                    device,
                    p13,
                    p2,
                    o13,
                    o2,
                    ids,
                    active,
                    override=baseline_override,
                    warm_reps=args.warm_reps,
                    warm_trials=args.warm_trials,
                    cold_iters=args.cold_iters,
                    flush_bytes=flush_bytes,
                )
                cfg1, w1, c1, s13_1, s2_1 = _measure_plan(
                    device,
                    p13,
                    p2,
                    o13,
                    o2,
                    ids,
                    active,
                    override=None,
                    warm_reps=args.warm_reps,
                    warm_trials=args.warm_trials,
                    cold_iters=args.cold_iters,
                    flush_bytes=flush_bytes,
                )
                if not torch.equal(s13_0, s13_1):
                    raise RuntimeError(f"w13 mismatch at routes={routes}")
                if not torch.equal(s2_0, s2_1):
                    raise RuntimeError(f"w2 mismatch at routes={routes}")
                m0 = "bitmap" if cfg0.bitmap_routes else "none"
                m1 = (
                    "direct"
                    if cfg1.direct_routes
                    else ("bitmap" if cfg1.bitmap_routes else "none")
                )
                print(
                    f"{routes:>6} {m0 + '->' + m1:<18} "
                    f"{w0:8.3f} -> {w1:8.3f}  {w0 / w1:6.3f}x "
                    f"{c0:8.3f} -> {c1:8.3f}  {c0 / c1:6.3f}x"
                )
            del p13, p2, o13, o2, active
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
