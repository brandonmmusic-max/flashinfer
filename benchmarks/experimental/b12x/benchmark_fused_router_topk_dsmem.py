#!/usr/bin/env python3
"""Reproducible SM120 CUDA-graph benchmark for FusedRouterTopK DSMEM vs global split-K."""

from __future__ import annotations

import argparse

import torch

from b12x._lib.compile_plan import load_programs
from b12x.moe import fused_moe


def _bench_cuda_graph(
    fn,
    device: torch.device,
    *,
    warm_reps: int = 50,
    warm_trials: int = 30,
    cold_iters: int = 80,
    flush_bytes: int = 256 << 20,
) -> tuple[float, float]:
    for _ in range(10):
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

    for _ in range(5):
        g_batch.replay()
    torch.cuda.synchronize()
    warm_samples = []
    for _ in range(warm_trials):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g_batch.replay()
        ev1.record()
        ev1.synchronize()
        warm_samples.append((ev0.elapsed_time(ev1) * 1000.0) / warm_reps)
    warm_samples.sort()

    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.int32, device=device)
    for _ in range(10):
        flush_buf.zero_()
        g_single.replay()
    torch.cuda.synchronize()
    cold_samples = []
    for _ in range(cold_iters):
        flush_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g_single.replay()
        ev1.record()
        ev1.synchronize()
        cold_samples.append(ev0.elapsed_time(ev1) * 1000.0)
    cold_samples.sort()
    g_single.reset()
    g_batch.reset()
    return warm_samples[len(warm_samples) // 2], cold_samples[len(cold_samples) // 2]


def _run_case(
    device: torch.device,
    m: int,
    max_rows: int,
    hidden: int,
    experts: int,
    top_k: int,
    *,
    use_dsmem: bool | None,
    warm_reps: int,
    warm_trials: int,
    cold_iters: int,
    flush_bytes: int,
):
    gen = torch.Generator(device=device).manual_seed(2026 + m + experts)
    x = (torch.randn((m, hidden), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((experts, hidden), device=device, generator=gen) * 0.05).bfloat16()
    cb = (
        torch.randn((experts,), device=device, generator=gen, dtype=torch.float32) * 0.1
    )

    runner = fused_moe.compile_fused_router_topk(
        device.index,
        hidden,
        experts,
        top_k,
        max_rows=max_rows,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
        use_dsmem=use_dsmem,
    )
    load_programs(runner)
    partials = (
        torch.empty((0,), dtype=torch.float32, device=device)
        if runner.use_dsmem
        else torch.empty(
            fused_moe.fused_router_topk_partials_shape(
                max_rows, experts, runner.split_k
            ),
            dtype=torch.float32,
            device=device,
        )
    )
    counter = torch.zeros(
        fused_moe.fused_router_topk_counter_shape(experts),
        dtype=torch.int32,
        device=device,
    )
    logits = torch.empty((m, experts), dtype=torch.float32, device=device)
    tl = torch.empty((m, top_k), dtype=torch.float32, device=device)
    ids = torch.empty((m, top_k), dtype=torch.int32, device=device)
    rw = torch.empty((m, top_k), dtype=torch.float32, device=device)

    def call():
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ids,
            rw,
            router_logits=logits,
            correction_bias=cb,
            routed_scaling_factor=2.5,
        )

    warm_us, cold_us = _bench_cuda_graph(
        call,
        device,
        warm_reps=warm_reps,
        warm_trials=warm_trials,
        cold_iters=cold_iters,
        flush_bytes=flush_bytes,
    )
    if not torch.all(counter == 0):
        raise RuntimeError(f"Non-zero arrive_counter after replay: {counter}")
    return runner.split_k, runner.use_dsmem, warm_us, cold_us, ids.clone(), rw.clone()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm-reps", type=int, default=50)
    parser.add_argument("--warm-trials", type=int, default=30)
    parser.add_argument("--cold-iters", type=int, default=80)
    parser.add_argument("--flush-mb", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = device.index
    print(
        f"Device: {torch.cuda.get_device_name(ordinal)} "
        f"(cc={torch.cuda.get_device_capability(ordinal)})"
    )
    shapes = [
        (5120, 384, 8, 1, 32),
        (5120, 384, 8, 2, 32),
        (5120, 384, 8, 4, 32),
        (5120, 384, 8, 8, 32),
        (5120, 384, 8, 16, 32),
        (5120, 384, 8, 24, 32),
        (5120, 384, 8, 32, 32),
        (5120, 384, 8, 1, 1),
        (5120, 384, 8, 8, 8),
        (5120, 384, 8, 16, 16),
        (5120, 128, 3, 8, 8),
        (2048, 256, 8, 8, 8),
        (2560, 512, 10, 8, 8),
    ]
    print(
        f"{'Shape (H,E,K,M,mr)':<24} {'sk/mode':>9} {'Warm base->auto (us)':>24} "
        f"{'W-Spd':>7} {'Cold base->auto (us)':>24} {'C-Spd':>7}"
    )
    flush_bytes = args.flush_mb << 20
    for h, e, k, m, mr in shapes:
        sk0, d0, w0, c0, ids0, rw0 = _run_case(
            device,
            m,
            mr,
            h,
            e,
            k,
            use_dsmem=False,
            warm_reps=args.warm_reps,
            warm_trials=args.warm_trials,
            cold_iters=args.cold_iters,
            flush_bytes=flush_bytes,
        )
        sk1, d1, w1, c1, ids1, rw1 = _run_case(
            device,
            m,
            mr,
            h,
            e,
            k,
            use_dsmem=None,
            warm_reps=args.warm_reps,
            warm_trials=args.warm_trials,
            cold_iters=args.cold_iters,
            flush_bytes=flush_bytes,
        )
        if d0:
            raise RuntimeError("Baseline use_dsmem=False unexpectedly used DSMEM")
        if not torch.equal(ids0, ids1):
            raise RuntimeError(f"Top-K ID mismatch on {(h, e, k, m, mr)}")
        torch.testing.assert_close(rw0, rw1, atol=1e-4, rtol=1e-4)
        label = f"{h},{e},{k},M={m},mr={mr}"
        mode_tag = "D" if d1 else "G"
        print(
            f"{label:<24} {sk0:>2}->{sk1:>2}({mode_tag}) "
            f"{w0:8.3f} -> {w1:8.3f}    {w0 / w1:6.3f}x "
            f"{c0:8.3f} -> {c1:8.3f}    {c0 / c1:6.3f}x"
        )


if __name__ == "__main__":
    main()
