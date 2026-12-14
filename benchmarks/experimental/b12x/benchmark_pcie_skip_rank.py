# SPDX-License-Identifier: Apache-2.0
"""Benchmark and verify asymmetric PCIe skip_rank collectives on multi-GPU hosts.

Compares ``skip_rank=-1`` (symmetric all-ranks reducer ownership) against
auto-detected or explicit ``skip_rank`` across the three 2-hop RSAG / pull
collectives that support narrow-link exclusion:

1. ``PCIeOneshotAllReduce`` (``remote_push_rsag``)
2. ``PCIeTwoShotBF16`` (``pull``)
3. ``ClusterMhcAllReducePostYNorm`` (``rsag``)

Launch with ``torch.distributed.run`` and an explicit ``CUDA_VISIBLE_DEVICES``
assignment, for example on an asymmetric ``[16, 16, 8, 16]`` 4-GPU host::

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,4 \\
        torchrun --standalone --nproc_per_node=4 \\
        benchmarks/experimental/b12x/benchmark_pcie_skip_rank.py
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "flashinfer/experimental/b12x/_compat"))

import torch
import torch.distributed as dist

from b12x._lib.compile_plan import load_programs
from b12x.comm.pcie import _oneshot_preparation as oneshot_prep
from b12x.comm.pcie import _twoshot_preparation as twoshot_prep
from b12x.comm.pcie._skip_rank import (
    negotiate_pcie_skip_rank,
    pull_shard_divisor,
    query_local_pcie_link_width,
)
from b12x.comm.pcie.pcie_allreduce import PCIeAllReduce
from b12x.comm.pcie.pcie_oneshot import PCIeOneshotAllReduce
from b12x.comm.pcie.pcie_twoshot_bf16 import PCIeTwoShotBF16
from b12x.norm.mhc._split_lagged import compile_cluster_allreduce_post_y_norm
from b12x.preparation import CollectiveRequirement, FrozenMapping, PreparationSession


def _git_head_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode("ascii")
            .strip()
        )
    except Exception:
        return "unknown"


def _canonical_bf16_reference(operands: torch.Tensor) -> torch.Tensor:
    """Canonical 0..W-1 FP32 sum rounded to BF16 matching Lamport +0.0->-0.0 encoding."""
    acc = None
    for rank in range(operands.shape[0]):
        bits = operands[rank].view(torch.uint16)
        encoded = torch.where(
            bits == 0,
            torch.tensor(0x8000, dtype=torch.uint16, device=operands.device),
            bits,
        )
        f32 = encoded.view(torch.bfloat16).float()
        acc = f32 if acc is None else (acc + f32)
    return acc.to(torch.bfloat16)


def _twoshot_pull_reference(
    operands: torch.Tensor,
    *,
    skip_rank: int,
) -> torch.Tensor:
    """Exact owner-first FP32 sum rounded once to BF16 for PCIeTwoShotBF16 pull."""
    world_size, elements = operands.shape
    total_packs = elements // 8
    divisor = pull_shard_divisor(world_size, skip_rank, transport="pull")
    shard_packs = (total_packs + divisor - 1) // divisor
    active_reducers = [r for r in range(world_size) if r != skip_rank]
    result = torch.empty(elements, dtype=torch.bfloat16, device=operands.device)
    for slot_idx, owner in enumerate(active_reducers):
        begin = min(elements, slot_idx * shard_packs * 8)
        end = min(elements, (slot_idx + 1) * shard_packs * 8)
        if begin >= end:
            continue
        acc = torch.zeros(end - begin, dtype=torch.float32, device=operands.device)
        acc = acc + operands[owner, begin:end].float()
        for peer_index in range(1, world_size):
            src = (owner + peer_index) % world_size
            acc = acc + operands[src, begin:end].float()
        result[begin:end] = acc.to(torch.bfloat16)
    return result


def _time_interleaved_graphs(
    graphs: dict[str, torch.cuda.CUDAGraph],
    *,
    world_size: int,
    warmup: int,
    samples: int,
    replays: int,
    chain: int,
) -> tuple[dict[str, float], list[dict[str, list[float]]]]:
    arm_names = list(graphs.keys())
    for graph in graphs.values():
        for _ in range(warmup):
            graph.replay()
    torch.cuda.synchronize()
    dist.barrier()

    per_arm_samples: dict[str, list[float]] = {arm: [] for arm in arm_names}
    for sample_idx in range(samples):
        order = arm_names if sample_idx % 2 == 0 else list(reversed(arm_names))
        for arm in order:
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graphs[arm].replay()
            end.record()
            end.synchronize()
            per_arm_samples[arm].append(
                start.elapsed_time(end) * 1000.0 / (replays * chain)
            )
    gathered: list[dict[str, list[float]] | None] = [None] * world_size
    dist.all_gather_object(gathered, per_arm_samples)
    rank_samples = [entry for entry in gathered if entry is not None]
    max_rank_median = {
        arm: max(median(entry[arm]) for entry in rank_samples) for arm in arm_names
    }
    return max_rank_median, rank_samples


def _make_manager(
    *,
    device: torch.device,
    max_size: int,
    skip_rank_env: str,
) -> PCIeAllReduce:
    prev = os.environ.get("B12X_PCIE_SKIP_RANK")
    os.environ["B12X_PCIE_SKIP_RANK"] = skip_rank_env
    try:
        manager = PCIeAllReduce.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            single_channel=True,
            max_size=max_size,
            eager_buffer_bytes=max_size,
        )
        manager.prepare_channels(("benchmark:skip_rank",))
        return manager
    finally:
        if prev is None:
            os.environ.pop("B12X_PCIE_SKIP_RANK", None)
        else:
            os.environ["B12X_PCIE_SKIP_RANK"] = prev


def _benchmark_rsag(
    *,
    managers: dict[str, PCIeAllReduce],
    sessions: dict[str, PreparationSession],
    sizes: list[int],
    rank: int,
    world_size: int,
    device: torch.device,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for nbytes in sizes:
        elems = nbytes // 2
        inp = torch.empty((elems,), dtype=torch.bfloat16, device=device)
        inp.fill_(rank + 1)
        outs = {
            arm: torch.empty((elems,), dtype=torch.bfloat16, device=device)
            for arm in ("sym", "asym")
        }
        graphs: dict[str, torch.cuda.CUDAGraph] = {}
        launch_meta: dict[str, dict[str, object]] = {}
        try:
            for arm in ("sym", "asym"):
                manager = managers[arm]
                session = sessions[arm]
                target = manager._runtime._prepared_channel_for_stream(None, None)
                query = oneshot_prep.query_from_runtime(
                    target,
                    surface="OneshotAllReduce.all_reduce",
                    call={"inp": inp, "out": outs[arm]},
                )
                call = {**query.call, "transport": "remote_push_rsag"}
                if args.rsag_threads > 0:
                    call["threads"] = args.rsag_threads
                if args.rsag_blocks > 0:
                    call["blocks"] = args.rsag_blocks
                if manager.skip_rank >= 0:
                    call["skip_rank"] = int(manager.skip_rank)
                else:
                    call.pop("skip_rank", None)
                query = replace(query, call=FrozenMapping(call))
                plan = oneshot_prep.plan(query, runtime=target)
                req_name = f"rsag-{arm}-{nbytes}"
                session.prepare(
                    (
                        plan.request(
                            name=req_name,
                            collective=CollectiveRequirement(
                                key=req_name, ranks=tuple(range(world_size))
                            ),
                            prepare_call=lambda state, out_t=outs[arm]: (
                                oneshot_prep._prepare_plain_call(
                                    state, inp=inp, out=out_t
                                )
                            ),
                        ),
                    ),
                    coordinator=lambda progress: (
                        progress.ready_collectives[0].key
                        if progress.ready_collectives
                        else None
                    ),
                )
                launch_meta[arm] = {
                    "skip_rank": int(call.get("skip_rank", -1)),
                    "threads": int(call["threads"]),
                    "blocks": int(call["blocks"]),
                }
                graph = torch.cuda.CUDAGraph()
                dist.barrier()
                with session.capture(), manager.capture(), torch.cuda.graph(graph):
                    for _ in range(args.chain):
                        target.all_reduce(inp, plan=plan, out=outs[arm])
                graphs[arm] = graph

            # Bit-exact 0-ULP parity on the captured graph across randomized + zero inputs.
            for step in range(3):
                gen = torch.Generator().manual_seed(args.seed + nbytes + step)
                operands = torch.randn(
                    (world_size, elems), generator=gen, dtype=torch.bfloat16
                )
                if step == 1:
                    operands[0, 0] = 0.0
                    operands[1, 0] = -0.0
                expected = _canonical_bf16_reference(operands)
                inp.copy_(operands[rank])
                for arm in ("sym", "asym"):
                    outs[arm].fill_(float("nan"))
                    torch.cuda.synchronize()
                    dist.barrier()
                    graphs[arm].replay()
                    torch.cuda.synchronize()
                torch.testing.assert_close(
                    outs["asym"].cpu(), outs["sym"].cpu(), rtol=0, atol=0
                )
                torch.testing.assert_close(outs["asym"].cpu(), expected, rtol=0, atol=0)

            medians, rank_samples = _time_interleaved_graphs(
                graphs,
                world_size=world_size,
                warmup=args.warmup,
                samples=args.samples,
                replays=args.replays,
                chain=args.chain,
            )
            speedup = medians["sym"] / medians["asym"]
            results.append(
                {
                    "bytes": nbytes,
                    "parity": "0-ULP exact",
                    "launch": launch_meta,
                    "sym_us": round(medians["sym"], 3),
                    "asym_us": round(medians["asym"], 3),
                    "speedup": round(speedup, 4),
                    "rank_medians_us": {
                        arm: [round(median(entry[arm]), 3) for entry in rank_samples]
                        for arm in ("sym", "asym")
                    },
                }
            )
        finally:
            for g in graphs.values():
                g.reset()
            torch.cuda.synchronize()
    return results


def _benchmark_twoshot_pull(
    *,
    asym_skip_rank: int,
    sizes: list[int],
    rank: int,
    world_size: int,
    device: torch.device,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    max_rows = (max(sizes) + 15) // 16
    runtimes = {
        "sym": PCIeTwoShotBF16.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=max_rows,
            row_elems=8,
            skip_rank=-1,
        ),
        "asym": PCIeTwoShotBF16.from_exchange_group(
            exchange_group=dist.group.WORLD,
            device=device,
            max_rows=max_rows,
            row_elems=8,
            skip_rank=asym_skip_rank,
        ),
    }
    sessions = {
        arm: PreparationSession(device=device, autotune=False, compile_workers=1)
        for arm in ("sym", "asym")
    }
    results: list[dict[str, object]] = []
    try:
        for nbytes in sizes:
            elems = nbytes // 2
            inp = torch.empty((elems,), dtype=torch.bfloat16, device=device)
            inp.fill_(rank + 1)
            outs = {
                arm: torch.empty((elems,), dtype=torch.bfloat16, device=device)
                for arm in ("sym", "asym")
            }
            graphs: dict[str, torch.cuda.CUDAGraph] = {}
            launch_meta: dict[str, dict[str, object]] = {}
            try:
                for arm in ("sym", "asym"):
                    session = sessions[arm]
                    target = runtimes[arm]
                    if not target.accepts(inp):
                        raise RuntimeError(
                            f"PCIeTwoShotBF16 rejects {nbytes} bytes ({arm})"
                        )
                    query = twoshot_prep.query_from_runtime(
                        target,
                        surface="PCIeTwoShotBF16.all_reduce",
                        call={"inp": inp, "out": outs[arm], "transport": "pull"},
                    )
                    plan = twoshot_prep.plan(query, runtime=target)
                    req_name = f"twoshot-pull-{arm}-{nbytes}"
                    session.prepare(
                        (
                            plan.request(
                                name=req_name,
                                collective=CollectiveRequirement(
                                    key=req_name, ranks=tuple(range(world_size))
                                ),
                                prepare_call=lambda state, out_t=outs[arm]: (
                                    twoshot_prep.prepared_call(
                                        state, payload=inp, out=out_t
                                    )
                                ),
                            ),
                        ),
                        coordinator=lambda progress: (
                            progress.ready_collectives[0].key
                            if progress.ready_collectives
                            else None
                        ),
                    )
                    prepared_call = plan.prepared.state.query.call
                    launch_meta[arm] = {
                        "skip_rank": int(prepared_call.get("skip_rank", -1)),
                        "threads": int(prepared_call["threads"]),
                        "block_limit": int(prepared_call["block_limit"]),
                    }
                    graph = torch.cuda.CUDAGraph()
                    dist.barrier()
                    with session.capture(), target.capture(), torch.cuda.graph(graph):
                        for _ in range(args.chain):
                            target.all_reduce(
                                inp,
                                plan=plan,
                                out=outs[arm],
                                threads=prepared_call["threads"],
                                block_limit=prepared_call["block_limit"],
                            )
                    graphs[arm] = graph

                max_bf16_diff = 0.0
                for step in range(3):
                    gen = torch.Generator().manual_seed(
                        args.seed + 10000 + nbytes + step
                    )
                    operands = torch.randn(
                        (world_size, elems), generator=gen, dtype=torch.bfloat16
                    )
                    inp.copy_(operands[rank])
                    for arm in ("sym", "asym"):
                        outs[arm].fill_(float("nan"))
                        torch.cuda.synchronize()
                        dist.barrier()
                        graphs[arm].replay()
                        torch.cuda.synchronize()
                        expected_exact = _twoshot_pull_reference(
                            operands, skip_rank=int(launch_meta[arm]["skip_rank"])
                        )
                        torch.testing.assert_close(
                            outs[arm].cpu(), expected_exact, rtol=0, atol=0
                        )
                    diff = float(
                        (outs["asym"].float() - outs["sym"].float()).abs().max().item()
                    )
                    max_bf16_diff = max(max_bf16_diff, diff)

                medians, rank_samples = _time_interleaved_graphs(
                    graphs,
                    world_size=world_size,
                    warmup=args.warmup,
                    samples=args.samples,
                    replays=args.replays,
                    chain=args.chain,
                )
                speedup = medians["sym"] / medians["asym"]
                results.append(
                    {
                        "bytes": nbytes,
                        "parity": f"exact owner-first (max_diff_vs_sym={max_bf16_diff:.4g})",
                        "launch": launch_meta,
                        "sym_us": round(medians["sym"], 3),
                        "asym_us": round(medians["asym"], 3),
                        "speedup": round(speedup, 4),
                        "rank_medians_us": {
                            arm: [
                                round(median(entry[arm]), 3) for entry in rank_samples
                            ]
                            for arm in ("sym", "asym")
                        },
                    }
                )
            finally:
                for g in graphs.values():
                    g.reset()
                torch.cuda.synchronize()
    finally:
        for sess in sessions.values():
            sess.close()
        for rt in runtimes.values():
            rt.close()
    return results


def _benchmark_cluster_mhc_rsag(
    *,
    asym_skip_rank: int,
    token_counts: list[int],
    hidden: int,
    rank: int,
    world_size: int,
    device: torch.device,
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    ordinal = int(device.index or 0)
    max_tokens = max(token_counts)
    buf_bytes = max(65536, ((max_tokens * hidden * 2 + 4095) // 4096) * 4096)
    channels: dict[str, PCIeOneshotAllReduce] = {}
    results: list[dict[str, object]] = []
    try:
        for arm, env_val in (("sym", "-1"), ("asym", str(asym_skip_rank))):
            prev = os.environ.get("B12X_PCIE_SKIP_RANK")
            os.environ["B12X_PCIE_SKIP_RANK"] = env_val
            try:
                channels[arm] = PCIeOneshotAllReduce.from_exchange_group(
                    exchange_group=dist.group.WORLD,
                    device=device,
                    eager_buffer_bytes=buf_bytes,
                    max_size=buf_bytes,
                )
            finally:
                if prev is None:
                    os.environ.pop("B12X_PCIE_SKIP_RANK", None)
                else:
                    os.environ["B12X_PCIE_SKIP_RANK"] = prev

        runners = {
            arm: compile_cluster_allreduce_post_y_norm(
                ordinal,
                hidden,
                world_size,
                rank,
                1e-6,
                torch.bfloat16,
                emit_mxfp8=False,
                has_addend=True,
                device_slot_selection=True,
                slot_bias=0,
                transport="rsag",
                skip_rank=-1 if arm == "sym" else asym_skip_rank,
            )
            for arm in ("sym", "asym")
        }
        for runner in runners.values():
            load_programs(runner)

        channel_states = {
            arm: channels[arm]._ext._state(channels[arm]._ptr)
            for arm in ("sym", "asym")
        }
        for arm, st in channel_states.items():
            if st.eager_tables is None or st.plain_payload_ready_region_packs <= 0:
                raise RuntimeError(
                    f"ClusterMhcAllReducePostYNorm requires payload-ready IPC tables ({arm})"
                )

        for tokens in token_counts:
            gen = torch.Generator().manual_seed(args.seed + 50000 + tokens)
            xs_cpu = (
                torch.randn(
                    (world_size, tokens, hidden), generator=gen, dtype=torch.bfloat16
                )
                * 0.5
            )
            adds_cpu = (
                torch.randn(
                    (world_size, tokens, hidden), generator=gen, dtype=torch.bfloat16
                )
                * 0.25
            )
            res_cpu = (
                torch.randn((tokens, 4, hidden), generator=gen, dtype=torch.bfloat16)
                * 0.5
            )
            pp_cpu = torch.rand((tokens, 4), generator=gen, dtype=torch.float32)
            pc_cpu = torch.softmax(
                torch.randn((tokens, 4, 4), generator=gen, dtype=torch.float32), dim=-1
            )
            inc_cpu = torch.softmax(
                torch.randn((tokens, 4), generator=gen, dtype=torch.float32), dim=-1
            )
            nw_cpu = (
                torch.randn((hidden,), generator=gen, dtype=torch.bfloat16) * 0.2 + 1.0
            )

            x = xs_cpu[rank].to(device=device).contiguous()
            addend = adds_cpu[rank].to(device=device).contiguous()
            residual = res_cpu.to(device=device).contiguous()
            prev_post = pp_cpu.to(device=device).contiguous()
            prev_comb = pc_cpu.to(device=device).contiguous()
            incoming = inc_cpu.to(device=device).contiguous()
            norm_weight = nw_cpu.to(device=device).contiguous()
            outs = {arm: torch.empty_like(residual) for arm in ("sym", "asym")}
            ys = {arm: torch.empty_like(x) for arm in ("sym", "asym")}

            graphs: dict[str, torch.cuda.CUDAGraph] = {}
            try:
                for arm in ("sym", "asym"):
                    st = channel_states[arm]
                    peer_table = st.eager_tables[0]
                    sig_table = st.signal_table_address
                    shard_packs = int(st.eager_buffer_bytes) // 16
                    region_packs = int(st.plain_payload_ready_region_packs)

                    # One eager call outside capture to warm module load cleanly.
                    dist.barrier()
                    runners[arm](
                        peer_table,
                        sig_table,
                        x,
                        residual,
                        prev_post,
                        prev_comb,
                        incoming,
                        norm_weight,
                        outs[arm],
                        ys[arm],
                        shard_packs=shard_packs,
                        payload_ready_region_packs=region_packs,
                        input_addend=addend,
                    )
                    torch.cuda.synchronize()

                    graph = torch.cuda.CUDAGraph()
                    dist.barrier()
                    with torch.cuda.graph(graph):
                        for _ in range(args.chain):
                            runners[arm](
                                peer_table,
                                sig_table,
                                x,
                                residual,
                                prev_post,
                                prev_comb,
                                incoming,
                                norm_weight,
                                outs[arm],
                                ys[arm],
                                shard_packs=shard_packs,
                                payload_ready_region_packs=region_packs,
                                input_addend=addend,
                            )
                    graphs[arm] = graph

                for arm in ("sym", "asym"):
                    outs[arm].fill_(float("nan"))
                    ys[arm].fill_(float("nan"))
                    torch.cuda.synchronize()
                    dist.barrier()
                    graphs[arm].replay()
                    torch.cuda.synchronize()
                torch.testing.assert_close(
                    outs["asym"].cpu(), outs["sym"].cpu(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    ys["asym"].cpu(), ys["sym"].cpu(), rtol=0, atol=0
                )

                medians, rank_samples = _time_interleaved_graphs(
                    graphs,
                    world_size=world_size,
                    warmup=args.warmup,
                    samples=args.samples,
                    replays=args.replays,
                    chain=args.chain,
                )
                speedup = medians["sym"] / medians["asym"]
                results.append(
                    {
                        "tokens": tokens,
                        "hidden": hidden,
                        "bytes": tokens * hidden * 2,
                        "parity": "0-ULP exact",
                        "sym_us": round(medians["sym"], 3),
                        "asym_us": round(medians["asym"], 3),
                        "speedup": round(speedup, 4),
                        "rank_medians_us": {
                            arm: [
                                round(median(entry[arm]), 3) for entry in rank_samples
                            ]
                            for arm in ("sym", "asym")
                        },
                    }
                )
            finally:
                for g in graphs.values():
                    g.reset()
                torch.cuda.synchronize()
    finally:
        for ch in channels.values():
            ch.close()
    return results


def _print_summary(report: dict[str, object]) -> None:
    topo = report["topology"]
    print("\n=== Asymmetric PCIe skip_rank Benchmark Summary ===", flush=True)
    print(f"Commit: {report['commit']}", flush=True)
    print(
        f"World size: {topo['world_size']}  Link widths: {topo['link_widths']}",
        flush=True,
    )
    print(
        f"Negotiated skip_rank: {topo['negotiated_skip_rank']}  "
        f"PCIeAllReduce(auto).skip_rank: {topo['allreduce_auto_skip_rank']}",
        flush=True,
    )
    for info in topo["ranks"]:
        print(
            f"  rank {info['rank']}: {info['gpu_name']}  BDF={info['pci_bdf']}  x{info['link_width']}",
            flush=True,
        )

    suites = report["suites"]
    if "rsag" in suites:
        print("\n### PCIeOneshotAllReduce (remote_push_rsag)", flush=True)
        print(
            "| Per-rank Bytes | Launch (T, B) | skip_rank=-1 (us) | skip_rank=auto (us) | Speedup | Parity |",
            flush=True,
        )
        print("|---:|---|---:|---:|---:|---|", flush=True)
        for row in suites["rsag"]:
            meta = row["launch"]["asym"]
            print(
                f"| {row['bytes']} | ({meta['threads']}, {meta['blocks']}) "
                f"| {row['sym_us']:.2f} | {row['asym_us']:.2f} | {row['speedup']:.3f}x | {row['parity']} |",
                flush=True,
            )

    if "twoshot_pull" in suites:
        print("\n### PCIeTwoShotBF16 (pull)", flush=True)
        print(
            "| Per-rank Bytes | Launch (T, B) | skip_rank=-1 (us) | skip_rank=auto (us) | Speedup | Parity |",
            flush=True,
        )
        print("|---:|---|---:|---:|---:|---|", flush=True)
        for row in suites["twoshot_pull"]:
            meta = row["launch"]["asym"]
            print(
                f"| {row['bytes']} | ({meta['threads']}, {meta['block_limit']}) "
                f"| {row['sym_us']:.2f} | {row['asym_us']:.2f} | {row['speedup']:.3f}x | {row['parity']} |",
                flush=True,
            )

    if "mhc" in suites:
        print("\n### ClusterMhcAllReducePostYNorm (rsag)", flush=True)
        print(
            "| Shape (M x H) | Per-rank Bytes | skip_rank=-1 (us) | skip_rank=auto (us) | Speedup | Parity |",
            flush=True,
        )
        print("|---|---:|---:|---:|---:|---|", flush=True)
        for row in suites["mhc"]:
            print(
                f"| {row['tokens']}x{row['hidden']} | {row['bytes']} "
                f"| {row['sym_us']:.2f} | {row['asym_us']:.2f} | {row['speedup']:.3f}x | {row['parity']} |",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suites",
        default="rsag,mhc",
        help="Comma-separated subset of: rsag, twoshot_pull, mhc",
    )
    parser.add_argument(
        "--rsag-bytes",
        default="32768,65536,131072,262144,524288,1048576",
        help="Per-rank BF16 payload sizes in bytes for remote_push_rsag",
    )
    parser.add_argument(
        "--twoshot-bytes",
        default="65536,131072,262144,524288,1048576,2097152",
        help="Per-rank BF16 payload sizes in bytes for PCIeTwoShotBF16 pull",
    )
    parser.add_argument(
        "--mhc-tokens",
        default="2,4,8,16,32",
        help="Token counts (M) for ClusterMhcAllReducePostYNorm rsag",
    )
    parser.add_argument("--mhc-hidden", type=int, default=4096)
    parser.add_argument(
        "--skip-rank",
        default="auto",
        help="B12X_PCIE_SKIP_RANK value for the asymmetric arm ('auto' or rank index)",
    )
    parser.add_argument("--rsag-threads", type=int, default=0)
    parser.add_argument("--rsag-blocks", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--replays", type=int, default=40)
    parser.add_argument("--chain", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    selected_suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    valid_suites = {"rsag", "twoshot_pull", "mhc"}
    if not selected_suites or any(s not in valid_suites for s in selected_suites):
        parser.error(
            f"--suites must be a comma-separated subset of {sorted(valid_suites)}"
        )

    rsag_sizes = [int(v) for v in args.rsag_bytes.split(",") if v.strip()]
    twoshot_sizes = [int(v) for v in args.twoshot_bytes.split(",") if v.strip()]
    mhc_tokens = [int(v) for v in args.mhc_tokens.split(",") if v.strip()]

    if any(v <= 0 or v % 16 != 0 for v in rsag_sizes):
        parser.error("--rsag-bytes values must be positive multiples of 16")
    if any(v <= 0 or v % 16 != 0 for v in twoshot_sizes):
        parser.error("--twoshot-bytes values must be positive multiples of 16")
    if (
        any(v <= 0 for v in mhc_tokens)
        or args.mhc_hidden <= 0
        or args.mhc_hidden % 8 != 0
    ):
        parser.error("--mhc-tokens must be positive and --mhc-hidden divisible by 8")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    world_size = dist.get_world_size()

    try:
        props = torch.cuda.get_device_properties(device)
        pci_bdf = (
            f"{int(props.pci_domain_id):04x}:"
            f"{int(props.pci_bus_id):02x}:"
            f"{int(props.pci_device_id):02x}.0"
        )
        local_width = query_local_pcie_link_width(device)
        rank_info = {
            "rank": rank,
            "local_rank": local_rank,
            "gpu_name": props.name,
            "pci_bdf": pci_bdf,
            "link_width": local_width,
        }
        gathered_info: list[dict[str, object] | None] = [None] * world_size
        dist.all_gather_object(gathered_info, rank_info)
        all_rank_info = [entry for entry in gathered_info if entry is not None]
        link_widths = [int(entry["link_width"]) for entry in all_rank_info]

        prev_env = os.environ.get("B12X_PCIE_SKIP_RANK")
        os.environ["B12X_PCIE_SKIP_RANK"] = args.skip_rank
        try:
            min_ws = 3 if selected_suites == ["twoshot_pull"] else 4
            negotiated_skip_rank = negotiate_pcie_skip_rank(
                device=device,
                exchange_group=dist.group.WORLD,
                world_size=world_size,
                min_world_size=min_ws,
            )
        finally:
            if prev_env is None:
                os.environ.pop("B12X_PCIE_SKIP_RANK", None)
            else:
                os.environ["B12X_PCIE_SKIP_RANK"] = prev_env

        if negotiated_skip_rank < 0:
            raise RuntimeError(
                f"asymmetric arm resolved skip_rank=-1 for widths={link_widths} "
                f"(pass --skip-rank=<rank> on symmetric hosts to measure forced skipping)"
            )

        suite_results: dict[str, object] = {}
        allreduce_auto_skip_rank = -1

        if "rsag" in selected_suites:
            max_size = max(rsag_sizes)
            managers = {
                "sym": _make_manager(
                    device=device, max_size=max_size, skip_rank_env="-1"
                ),
                "asym": _make_manager(
                    device=device, max_size=max_size, skip_rank_env=args.skip_rank
                ),
            }
            allreduce_auto_skip_rank = int(managers["asym"].skip_rank)
            if managers["sym"].skip_rank != -1:
                raise RuntimeError(
                    f"expected sym PCIeAllReduce.skip_rank == -1, got {managers['sym'].skip_rank}"
                )
            if allreduce_auto_skip_rank != negotiated_skip_rank:
                raise RuntimeError(
                    f"PCIeAllReduce(auto).skip_rank ({allreduce_auto_skip_rank}) "
                    f"!= negotiated ({negotiated_skip_rank})"
                )
            if (
                managers["asym"]._bf16_twoshot is not None
                and managers["asym"]._bf16_twoshot.skip_rank != -1
            ):
                raise RuntimeError(
                    "expected PCIeAllReduce default bf16_twoshot.skip_rank == -1"
                )
            sessions = {
                arm: PreparationSession(
                    device=device, autotune=False, compile_workers=1
                )
                for arm in ("sym", "asym")
            }
            try:
                suite_results["rsag"] = _benchmark_rsag(
                    managers=managers,
                    sessions=sessions,
                    sizes=rsag_sizes,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    args=args,
                )
            finally:
                for sess in sessions.values():
                    sess.close()
                for mgr in managers.values():
                    mgr.close()

        if "twoshot_pull" in selected_suites:
            suite_results["twoshot_pull"] = _benchmark_twoshot_pull(
                asym_skip_rank=negotiated_skip_rank,
                sizes=twoshot_sizes,
                rank=rank,
                world_size=world_size,
                device=device,
                args=args,
            )

        if "mhc" in selected_suites:
            suite_results["mhc"] = _benchmark_cluster_mhc_rsag(
                asym_skip_rank=negotiated_skip_rank,
                token_counts=mhc_tokens,
                hidden=args.mhc_hidden,
                rank=rank,
                world_size=world_size,
                device=device,
                args=args,
            )

        report = {
            "commit": _git_head_sha(),
            "topology": {
                "world_size": world_size,
                "link_widths": link_widths,
                "negotiated_skip_rank": negotiated_skip_rank,
                "allreduce_auto_skip_rank": allreduce_auto_skip_rank,
                "ranks": all_rank_info,
            },
            "args": {
                "suites": selected_suites,
                "rsag_bytes": rsag_sizes,
                "twoshot_bytes": twoshot_sizes,
                "mhc_tokens": mhc_tokens,
                "mhc_hidden": args.mhc_hidden,
                "skip_rank": args.skip_rank,
                "rsag_threads": args.rsag_threads,
                "rsag_blocks": args.rsag_blocks,
                "warmup": args.warmup,
                "samples": args.samples,
                "replays": args.replays,
                "chain": args.chain,
            },
            "suites": suite_results,
        }
        if rank == 0:
            _print_summary(report)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
    finally:
        torch.cuda.synchronize()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
