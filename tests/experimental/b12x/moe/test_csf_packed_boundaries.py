"""Packed CSF execution preserves live capacities and standalone route paths."""

from dataclasses import replace

import pytest
import torch

from b12x._lib.quant.csf_blocks_tuning import (
    CsfExpansionConfig,
    plan_csf_block_expansion,
)
from b12x.moe import fused_moe as moe
from b12x.preparation import PreparationSession, PreparedCall
from ..conftest import require_b12x
from .test_mxfp4_csf import _prepare_arms


@pytest.mark.parametrize(
    "kind", ["fused", "mapped", "prefetched", "prefetched_after_bind", "large"]
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_packed_csf_live_and_fallback_graphs(kind, dtype, monkeypatch):
    _check_csf_graphs(kind, dtype, monkeypatch)


@pytest.mark.parametrize(
    "route_mode,dtype",
    [("direct", torch.int32), ("packed", torch.int32), ("packed", torch.int64)],
)
@pytest.mark.parametrize("expansion_plan", [False, True])
def test_compiled_mapped_csf_graphs(route_mode, dtype, expansion_plan, monkeypatch):
    torch.compiler.reset()
    _check_csf_graphs(
        "mapped",
        dtype,
        monkeypatch,
        route_mode=route_mode,
        compiled=True,
        expansion_plan=expansion_plan,
    )


@pytest.mark.parametrize(
    "route_mode,dtype",
    [("direct", torch.int32), ("packed", torch.int32), ("packed", torch.int64)],
)
def test_compiled_csf_global_route_namespace(route_mode, dtype, monkeypatch):
    torch.compiler.reset()
    _check_csf_graphs(
        "mapped",
        dtype,
        monkeypatch,
        route_mode=route_mode,
        compiled=True,
        expansion_plan=True,
        route_experts=16,
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("routing", ["direct", "scan", "bitmap"])
def test_frozen_csf_first_mapped_binding(dtype, routing, monkeypatch):
    torch.compiler.reset()
    _check_csf_graphs(
        "mapped",
        dtype,
        monkeypatch,
        compiled=True,
        expansion_plan=True,
        prepare_mapped=False,
        compile_workers=3,
        token_capacity=4 if routing == "direct" else 33,
        bitmap_routes=routing == "bitmap",
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_mapped_staged_mxfp4_matches_whole_expert_and_clears_unrouted_outputs(
    compiled, monkeypatch
):
    _check_csf_graphs(
        "mapped",
        torch.int32,
        monkeypatch,
        compiled=compiled,
        route_experts=16,
        staged=True,
    )


def _check_csf_graphs(
    kind,
    dtype,
    monkeypatch,
    *,
    route_mode="packed",
    compiled=False,
    expansion_plan=False,
    route_experts=None,
    prepare_mapped=True,
    compile_workers=0,
    token_capacity=None,
    bitmap_routes=False,
    staged=False,
):
    device = require_b12x()
    capacity = (
        token_capacity if token_capacity is not None else 65 if kind == "large" else 4
    )
    experts, topk, hidden = 8, 2, 512
    route_experts = experts if route_experts is None else route_experts
    route_offset = experts if route_experts > experts else 0
    (native, compressed), scales = _prepare_arms(
        hidden,
        192,
        "w31",
        monkeypatch,
        activation_mode="a16",
        packing="mma_packed" if staged else "source_native",
    )
    decoder = compressed._impl.nvfp4_csf
    if kind in ("prefetched", "prefetched_after_bind"):
        assert moe.expand_scales(compressed)
    expansion = (
        plan_csf_block_expansion(
            decoder.first,
            decoder.second,
            routes=capacity * topk,
            ids_dtype=dtype,
            override=CsfExpansionConfig(groups_per_task=4, bitmap_routes=bitmap_routes),
        )
        if expansion_plan
        else None
    )
    config = moe.MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode=route_mode,
        w4a16_tile_config=(128, 64, 64, 128) if route_mode == "packed" else None,
        w4a16_block_size_m=16 if route_mode == "packed" else None,
        w4a16_pipeline_stages=3 if route_mode == "packed" else None,
        csf_inline_scales=False,
    )
    plans = tuple(
        moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(
                max_tokens=capacity, top_k=topk, route_num_experts=route_experts
            ),
            invocation={"fast_math": False},
            override=replace(config, w4a16_packed_schedule="split")
            if staged and owner is compressed
            else config,
            scale_expansion=expansion if owner is compressed else None,
        )
        for owner in (native, compressed)
    )
    source = torch.randn(capacity, hidden, device=device, dtype=torch.bfloat16) * 0.1
    ids = (
        torch.arange(capacity * topk, device=device, dtype=dtype)
        .reshape(capacity, topk)
        .add(route_offset)
        % route_experts
    )
    weights = torch.full((capacity, topk), 0.5, device=device)
    mapping = (
        torch.arange(route_experts - 1, -1, -1, dtype=torch.int32, device=device)
        % experts
        if kind == "mapped"
        else None
    )

    if mapping is not None:
        mapping[route_offset] = -1

    def bind(state, rows, plan=None, mapped=True):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        )
        output = torch.empty_like(source[:rows])
        bind_call = (
            state.bind if plan is None else lambda **kwargs: moe.bind(plan, **kwargs)
        )
        binding = bind_call(
            a=source[:rows],
            topk_ids=ids[:rows],
            topk_weights=weights[:rows],
            output=output,
            scratch=scratch,
            input_scales_static=True,
            route_expert_map=mapping if mapped else None,
            scales_expanded=kind == "prefetched",
        )
        if kind == "prefetched_after_bind":
            binding = replace(binding, scales_expanded=True)
        return binding, output, scratch

    def prepare(state):
        binding, output, scratch = bind(state, capacity, mapped=prepare_mapped)
        return PreparedCall(run=binding.run, output=output, owners=(binding, scratch))

    def prepare_scales(state):
        active = torch.empty(experts, dtype=torch.int32, device=device)
        binding = state.bind(
            ids=ids,
            out13=compressed._impl.w1_blockscale,
            out2=compressed._impl.w2_blockscale,
            scratch=active,
        )
        return PreparedCall(run=binding.run, owners=(binding, active))

    with PreparationSession(
        device=device, autotune=compile_workers > 0, compile_workers=compile_workers
    ) as session:
        requests = tuple(
            plan.request(
                name=f"packed-csf-boundary-{i}",
                prepare_call=prepare,
                dependencies=("mapped-scales",)
                if expansion is not None and i == 1
                else (),
            )
            for i, plan in enumerate(plans)
        )
        if expansion is not None:
            requests = (
                expansion.request(name="mapped-scales", prepare_call=prepare_scales),
                *requests,
            )
        session.prepare(requests)
        session.freeze()
        for rows in (capacity,) if route_mode == "direct" else (1, 3, capacity):
            bindings = tuple(
                bind(plan.prepared.state, rows, plan if compiled else None)
                for plan in plans
            )
            assert getattr(bindings[1][0], "csf_route_pack", False) == (
                kind in ("fused", "prefetched_after_bind")
            )
            graphs = []
            for binding, _, _ in bindings:

                def run(binding=binding):
                    return moe.run(binding=binding)

                forward = torch.compile(run, fullgraph=True) if compiled else run
                forward()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    forward()
                graphs.append(graph)
            for pattern in (0, 1, 2):
                ids.copy_(
                    torch.arange(capacity * topk, device=device, dtype=dtype)
                    .reshape(capacity, topk)
                    .add(route_offset)
                    % route_experts
                )
                if pattern == 1:
                    ids[0, 0] = -1
                    ids[rows - 1, -1] = route_experts
                    if mapping is not None:
                        mapping[route_offset + 1 : route_offset + 3] = 5
                        mapping[-1] = experts
                elif pattern == 2:
                    ids.fill_(-1)
                    if mapping is not None:
                        mapping.fill_(-1)
                elif mapping is not None:
                    mapping.copy_(
                        torch.arange(
                            route_experts - 1, -1, -1, dtype=torch.int32, device=device
                        )
                        % experts
                    )
                    mapping[route_offset] = -1
                source.neg_()
                for scale in scales[0]:
                    scale.view(torch.uint8).fill_(0xFF)
                if kind in ("prefetched", "prefetched_after_bind"):
                    assert moe.expand_scales(compressed)
                for binding, output, _ in bindings:
                    output.fill_(float("nan"))
                    for buffer in (
                        binding.packed_route_indices,
                        binding.block_expert_ids,
                        binding.packed_route_count,
                    ):
                        buffer.fill_(-42)
                before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                for graph in graphs:
                    graph.replay()
                torch.cuda.synchronize()
                assert (
                    torch.cuda.memory_stats(device)["allocation.all.allocated"]
                    == before
                )
                torch.testing.assert_close(
                    bindings[0][1], bindings[1][1], rtol=0, atol=0
                )
                if pattern == 0:
                    assert torch.isfinite(bindings[0][1]).all()
                    assert torch.count_nonzero(bindings[0][1]).item() > 0
                if pattern == 2:
                    assert torch.count_nonzero(bindings[1][1]).item() == 0
            for graph in graphs:
                graph.reset()


@pytest.mark.parametrize(
    "tokens,topk,expected_cap,expected_rounded",
    [
        (8, 10, 80, 128),
        (12, 10, 160, 256),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_untuned_w4a16_sm121_default_csf_route_pack_graph_parity(
    tokens, topk, expected_cap, expected_rounded, dtype, monkeypatch
):
    device = require_b12x()
    experts, hidden, intermediate = 384, 512, 192
    routes = tokens * topk
    (native, compressed), scales = _prepare_arms(
        hidden,
        intermediate,
        "w31",
        monkeypatch,
        experts=experts,
        activation_mode="a16",
    )
    expansion = moe.plan_scale_expansion(
        compressed,
        routes=routes,
        ids_dtype=dtype,
    )
    plans = tuple(
        moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=topk),
            invocation={"fast_math": False},
            scale_expansion=expansion if owner is compressed else None,
        )
        for owner in (native, compressed)
    )
    source = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16) * 0.1
    ids = (
        torch.arange(routes, device=device, dtype=dtype).reshape(tokens, topk) % experts
    )
    weights = torch.full((tokens, topk), 1.0 / topk, device=device)

    def bind(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        )
        output = torch.empty_like(source)
        binding = state.bind(
            a=source,
            topk_ids=ids,
            topk_weights=weights,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        return binding, output, scratch

    def prepare(state):
        binding, output, scratch = bind(state)
        return PreparedCall(run=binding.run, output=output, owners=(binding, scratch))

    def prepare_scales(state):
        active = torch.empty(experts, dtype=torch.int32, device=device)
        binding = state.bind(
            ids=ids.reshape(-1),
            out13=compressed._impl.w1_blockscale,
            out2=compressed._impl.w2_blockscale,
            scratch=active,
        )
        return PreparedCall(run=binding.run, owners=(binding, active))

    cc = torch.cuda.get_device_capability(device)
    uses_direct_routes = cc in ((12, 0), (12, 1))
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                expansion.request(name="default-scales", prepare_call=prepare_scales),
                plans[0].request(name="native-w4a16", prepare_call=prepare),
                plans[1].request(
                    name="compressed-w4a16",
                    prepare_call=prepare,
                    dependencies=("default-scales",),
                ),
            )
        )
        exp_cfg = expansion.selection.config
        moe_cfg = (
            plans[1].selection.config
            if plans[1].selection is not None
            else plans[1].prepared.state.config
        )
        assert exp_cfg.direct_routes is uses_direct_routes
        assert exp_cfg.bitmap_routes is (not uses_direct_routes)
        assert moe_cfg.backend == "w4a16"
        if uses_direct_routes:
            assert moe_cfg.csf_inline_scales is False
        session.freeze()

        bindings = tuple(bind(plan.prepared.state) for plan in plans)
        csf_binding = bindings[1][0]
        assert csf_binding.csf_route_pack is uses_direct_routes
        route_pack = csf_binding.route_pack_launches
        assert route_pack is not None
        assert route_pack.numel_capacity == expected_cap
        assert (1 << (route_pack.numel_capacity - 1).bit_length()) == expected_rounded

        graphs = []
        for binding, _, _ in bindings:
            moe.run(binding=binding)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                moe.run(binding=binding)
            graphs.append(graph)

        for pattern in (0, 1, 2):
            ids.copy_(
                torch.arange(routes, device=device, dtype=dtype).reshape(tokens, topk)
                % experts
            )
            if pattern == 1:
                ids[0, 0] = -1
                ids[tokens - 1, -1] = experts
            elif pattern == 2:
                ids.fill_(-1)
            source.neg_()
            for scale in scales[0]:
                scale.view(torch.uint8).fill_(0xFF)
            for binding, output, _ in bindings:
                output.fill_(float("nan"))
                for buffer in (
                    binding.packed_route_indices,
                    binding.block_expert_ids,
                    binding.packed_route_count,
                ):
                    buffer.fill_(-42)
            before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            for graph in graphs:
                graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
            torch.testing.assert_close(bindings[0][1], bindings[1][1], rtol=0, atol=0)
            if pattern == 0:
                assert torch.isfinite(bindings[1][1]).all()
                assert torch.count_nonzero(bindings[1][1]).item() > 0
            if pattern == 2:
                assert torch.count_nonzero(bindings[1][1]).item() == 0
        for graph in graphs:
            graph.reset()


def test_sm120_csf_expansion_default_direct_routes_boundaries():
    """SM120 enables direct_routes (groups_per_task=8) for 64 <= routes <= min(E//2, 192)."""
    from b12x._lib.quant.csf_blocks_tuning import (
        TUNING,
        CsfExpansionQuery,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
    geom_w13 = (1152, 160, 1, 5, 0, 0, 384, 0, 0)
    geom_w2 = (5120, 20, 1, 5, 0, 0, 384, 0, 0)

    for routes, want_direct, want_bitmap in (
        (32, False, False),
        (63, False, False),
        (64, True, False),
        (128, True, False),
        (192, True, False),
        (193, False, True),
        (384, False, True),
        (6144, False, False),
    ):
        q = CsfExpansionQuery(geom_w13, geom_w2, routes, "int32")
        cfg = TUNING.default_config(q, sm120)
        TUNING.validate_config(q, cfg, sm120)
        assert cfg.groups_per_task == 8
        assert cfg.shared_exceptions is False
        assert cfg.direct_routes is want_direct
        assert cfg.bitmap_routes is want_bitmap

    # Independently exercise routes <= experts // 2 (E=126 vs 128 at routes=64)
    # and routes <= _SM120_DIRECT_ROUTES_MAX (E=512 at routes=192 vs 193).
    geom_128 = (512, 128, 4, 9, 512, 128, 128, 0, 1)
    geom_126 = (512, 128, 4, 9, 512, 128, 126, 0, 1)
    geom_512 = (1280, 160, 4, 9, 1280, 160, 512, 0, 1)
    for geom, routes, want_direct, want_bitmap in (
        (geom_128, 64, True, False),
        (geom_126, 64, False, True),
        (geom_512, 192, True, False),
        (geom_512, 193, False, True),
    ):
        q = CsfExpansionQuery(geom, geom, routes, "int64")
        cfg = TUNING.default_config(q, sm120)
        TUNING.validate_config(q, cfg, sm120)
        assert cfg.groups_per_task == 8
        assert cfg.shared_exceptions is False
        assert cfg.direct_routes is want_direct
        assert cfg.bitmap_routes is want_bitmap

    q_mid = CsfExpansionQuery(geom_w13, geom_w2, 128, "int32")
    cfg_other = TUNING.default_config(q_mid, sm103)
    assert cfg_other.groups_per_task == 8
    assert cfg_other.direct_routes is False
    assert cfg_other.bitmap_routes is True
