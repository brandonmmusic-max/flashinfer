"""CPU boundary/invariance and GPU CUDA-graph parity tests for SM121 FP8 DSA defaults."""

from __future__ import annotations

import pytest
import torch

from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer import paged, scratch
from b12x.attention.dsa_indexer.contiguous_kernel import (
    resolve_contiguous_prefill_block_k,
)
from b12x.attention.dsa_indexer.kernel import _resolve_stream_scorer_ctas_for_sms

from tests.experimental.b12x.conftest import require_b12x


def _mock_cuda_props(monkeypatch, *, minor: int, sm_count: int) -> None:
    props = type(
        "_Props",
        (),
        {
            "major": 12,
            "minor": minor,
            "multi_processor_count": sm_count,
            "name": f"mock SM12{minor}",
        },
    )()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    monkeypatch.setattr(
        scratch,
        "effective_cooperative_sms",
        lambda _dev, reserve_sms=0, *, available_sms=None: max(
            1,
            (sm_count if available_sms is None else int(available_sms))
            - int(reserve_sms),
        ),
    )


@pytest.mark.parametrize(
    "rows,expected_sm121",
    [
        (1, 48),
        (4, 12),
        (5, 9),
        (6, 8),
        (7, 6),
        (8, 6),
        (9, 5),
        (10, 4),
        (12, 4),
        (13, 3),
        (15, 3),
        (16, 3),
        (17, 2),
        (20, 2),
        (24, 2),
        (25, 3),
        (28, 3),
        (32, 3),
        (33, 4),
        (36, 4),
        (40, 1),
        (48, 1),
        (49, 4),
        (56, 4),
        (60, 4),
        (61, 3),
        (64, 3),
        (65, 2),
        (72, 2),
        (73, 1),
        (80, 1),
        (96, 1),
        (128, 1),
    ],
)
def test_sm121_stream_scorer_ctas_wave_alignment_and_invariance(
    rows: int, expected_sm121: int
) -> None:
    assert (
        _resolve_stream_scorer_ctas_for_sms(
            num_sms=48,
            q_rows=rows,
            compute_capability=(12, 1),
        )
        == expected_sm121
    )
    # Non-SM121 and deviceless callers remain on ceil(num_sms / rows).
    expected_generic = max(1, (48 + rows - 1) // rows)
    for cap in (None, (10, 3), (12, 0)):
        assert (
            _resolve_stream_scorer_ctas_for_sms(
                num_sms=48,
                q_rows=rows,
                compute_capability=cap,
            )
            == expected_generic
        )
    # Above 48 SMs, SM121 falls back to the generic formula.
    assert _resolve_stream_scorer_ctas_for_sms(
        num_sms=80,
        q_rows=rows,
        compute_capability=(12, 1),
    ) == max(1, (80 + rows - 1) // rows)


@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize(
    "rows", [256, 352, 383, 384, 512, 640, 768, 896, 1023, 1024, 2048]
)
def test_sm121_contiguous_prefill_block_k_threshold_and_invariance(
    monkeypatch, num_heads: int, rows: int
) -> None:
    monkeypatch.delenv("B12X_DSA_CONTIGUOUS_PREFILL_THRESHOLD", raising=False)
    monkeypatch.delenv("B12X_DSA_CONTIGUOUS_PREFILL_BLOCK_K", raising=False)

    expected_sm121 = 512 if rows >= 384 else 256
    assert (
        resolve_contiguous_prefill_block_k(
            valid_q_rows=rows,
            k_rows=8192,
            num_heads=num_heads,
            compute_capability=(12, 1),
        )
        == expected_sm121
    )
    expected_other = 512 if rows >= 1024 else 256
    for cap in (None, (10, 3), (12, 0)):
        assert (
            resolve_contiguous_prefill_block_k(
                valid_q_rows=rows,
                k_rows=8192,
                num_heads=num_heads,
                compute_capability=cap,
            )
            == expected_other
        )


def test_sm121_contiguous_prefill_block_k_guards(monkeypatch) -> None:
    monkeypatch.delenv("B12X_DSA_CONTIGUOUS_PREFILL_THRESHOLD", raising=False)
    monkeypatch.delenv("B12X_DSA_CONTIGUOUS_PREFILL_BLOCK_K", raising=False)

    # 4-head prefill remains on compact block_k=256 on SM121.
    assert (
        resolve_contiguous_prefill_block_k(
            valid_q_rows=512,
            k_rows=8192,
            num_heads=4,
            compute_capability=(12, 1),
        )
        == 256
    )
    # Short K below 4096 remains on block_k=256 on SM121.
    assert (
        resolve_contiguous_prefill_block_k(
            valid_q_rows=512,
            k_rows=2048,
            num_heads=32,
            compute_capability=(12, 1),
        )
        == 256
    )
    # Explicit env override honors SM121 min_q_rows=384 and rejects 256.
    monkeypatch.setenv("B12X_DSA_CONTIGUOUS_PREFILL_BLOCK_K", "512")
    assert (
        resolve_contiguous_prefill_block_k(
            valid_q_rows=384,
            k_rows=4096,
            num_heads=32,
            compute_capability=(12, 1),
        )
        == 512
    )
    with pytest.raises(ValueError, match="unsupported"):
        resolve_contiguous_prefill_block_k(
            valid_q_rows=256,
            k_rows=4096,
            num_heads=32,
            compute_capability=(12, 1),
        )


@pytest.mark.parametrize("minor,sm_count", [(0, 170), (1, 48)])
def test_plan_indexer_scratch_sm12x_routes_and_stream_ctas(
    monkeypatch, minor: int, sm_count: int
) -> None:
    _mock_cuda_props(monkeypatch, minor=minor, sm_count=sm_count)
    dev = torch.device("cuda", 0)

    # Decode topk=512 at 8 rows: paged_tiled on SM121, paged_fused on SM120.
    plan_512 = scratch.plan_indexer_scratch(
        scratch.B12XIndexerScratchCaps(
            device=dev,
            source_layout=scratch.INDEXER_SOURCE_LAYOUT_PAGED,
            num_q_heads=64,
            max_q_rows=8,
            max_page_table_width=256,
            topk=512,
            mode="decode",
        )
    )
    assert plan_512.layout.route == ("paged_tiled" if minor == 1 else "paged_fused")

    # Decode paged_tiled at 32 and 64 rows: wave-aligned 3 CTAs/row on SM121.
    for rows in (32, 64):
        plan_tiled = scratch.plan_indexer_scratch(
            scratch.B12XIndexerScratchCaps(
                device=dev,
                source_layout=scratch.INDEXER_SOURCE_LAYOUT_PAGED,
                num_q_heads=4,
                max_q_rows=rows,
                max_page_table_width=256,
                topk=2048,
                mode="decode",
            )
        )
        assert plan_tiled.layout.route == "paged_tiled"
        expected_sc = 3 if minor == 1 else max(1, (sm_count + rows - 1) // rows)
        assert plan_tiled.layout.stream_scorer_ctas == expected_sc

    # Prefill at 512 rows, 32 heads: block_k=512 on SM121, block_k=256 on SM120.
    plan_prefill = scratch.plan_indexer_scratch(
        scratch.B12XIndexerScratchCaps(
            device=dev,
            source_layout=scratch.INDEXER_SOURCE_LAYOUT_PAGED,
            num_q_heads=32,
            max_q_rows=512,
            max_page_table_width=256,
            topk=2048,
            mode="prefill",
            shared_page_table=True,
        )
    )
    assert plan_prefill.layout.route == "packed_contiguous"
    assert plan_prefill.layout.prefill_block_k == (512 if minor == 1 else 256)


def _make_fp8_pool(
    num_pages: int, page_size: int, device: torch.device
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(123)
    cache = torch.empty(
        (num_pages, page_size * (128 + 4)), dtype=torch.uint8, device=device
    )
    k_q = (
        (torch.randn((num_pages, page_size, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    k_s = (
        torch.rand((num_pages, page_size), generator=g, dtype=torch.float32) * 0.1
        + 0.05
    ).to(device)
    cache[:, : page_size * 128].copy_(
        k_q.view(torch.uint8).reshape(num_pages, page_size * 128)
    )
    cache[:, page_size * 128 :].copy_(
        k_s.view(torch.uint8).reshape(num_pages, page_size * 4)
    )
    return cache


def _run_graph_replay(fn, *, poison=None) -> None:
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        if poison is not None:
            poison()
        graph.replay()
        torch.cuda.synchronize()
    finally:
        graph.reset()


def test_dsa_indexer_meta_notes_is_string() -> None:
    assert isinstance(dsa_indexer.META.notes, str)
    assert "SM121" in dsa_indexer.META.notes


@pytest.mark.parametrize(
    "num_heads,topk,rows", [(4, 2048, 32), (4, 2048, 64), (32, 2048, 32)]
)
def test_sm121_wave_aligned_stream_scorer_cuda_graph_parity(
    num_heads: int, topk: int, rows: int
) -> None:
    device = require_b12x()
    cap = torch.cuda.get_device_capability(device)
    page_size = 64
    cap_pages = 256
    kv_len = 8192
    index_k_cache = _make_fp8_pool(cap_pages + 8, page_size, device)
    g = torch.Generator(device="cpu").manual_seed(7 + rows + num_heads)
    q_fp8 = (
        (torch.randn((rows, num_heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = (
        torch.rand((rows, num_heads), generator=g, dtype=torch.float32) + 0.1
    ).to(device)
    base = torch.arange(cap_pages, dtype=torch.int32, device=device)
    pt = torch.stack(
        [torch.roll(base, shifts=int((i * 11) % cap_pages)) for i in range(rows)]
    )
    seqlens = torch.full((rows,), kv_len, dtype=torch.int32, device=device)
    active_width = torch.tensor([kv_len], dtype=torch.int32, device=device)

    plan_auto = scratch.plan_indexer_paged_scratch(
        scratch.B12XIndexerPagedScratchCaps(
            device=device,
            num_q_heads=num_heads,
            max_q_rows=rows,
            max_page_table_width=cap_pages,
            topk=topk,
            page_size=page_size,
            mode="decode",
            route="auto",
        )
    )
    assert plan_auto.layout.route == "paged_tiled"
    if cap == (12, 1):
        assert plan_auto.layout.stream_scorer_ctas == 3

    out_auto = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores_auto = torch.empty((rows, topk), dtype=torch.float32, device=device)
    buf_auto = torch.zeros((plan_auto.layout.nbytes,), dtype=torch.uint8, device=device)
    bind_auto = plan_auto.bind(
        scratch=buf_auto,
        real_page_table=pt,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=num_heads,
    )
    _run_graph_replay(
        lambda: paged.index_topk_fp8(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=index_k_cache,
            binding=bind_auto,
            page_size=page_size,
            topk=topk,
            expected_num_q_heads=num_heads,
            out_indices=out_auto,
            out_scores=scores_auto,
            allow_transient_fold_buffers=False,
        ),
        poison=lambda: (out_auto.fill_(-1), scores_auto.fill_(float("nan"))),
    )

    from dataclasses import replace

    plan_ref = replace(
        plan_auto, layout=replace(plan_auto.layout, stream_scorer_ctas=1)
    )
    out_ref = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores_ref = torch.empty((rows, topk), dtype=torch.float32, device=device)
    buf_ref = torch.zeros((plan_ref.layout.nbytes,), dtype=torch.uint8, device=device)
    bind_ref = plan_ref.bind(
        scratch=buf_ref,
        real_page_table=pt,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=num_heads,
    )
    paged.index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=index_k_cache,
        binding=bind_ref,
        page_size=page_size,
        topk=topk,
        expected_num_q_heads=num_heads,
        out_indices=out_ref,
        out_scores=scores_ref,
        allow_transient_fold_buffers=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(scores_auto.sort(dim=-1).values, scores_ref.sort(dim=-1).values)


@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("rows", [6, 8, 12, 16])
def test_sm121_topk512_route_auto_cuda_graph_parity(num_heads: int, rows: int) -> None:
    device = require_b12x()
    cap = torch.cuda.get_device_capability(device)
    page_size = 64
    cap_pages = 256
    kv_len = 8192
    topk = 512
    index_k_cache = _make_fp8_pool(cap_pages + 8, page_size, device)
    g = torch.Generator(device="cpu").manual_seed(99 + rows + num_heads)
    q_fp8 = (
        (torch.randn((rows, num_heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = (
        torch.rand((rows, num_heads), generator=g, dtype=torch.float32) + 0.1
    ).to(device)
    base = torch.arange(cap_pages, dtype=torch.int32, device=device)
    pt = torch.stack(
        [torch.roll(base, shifts=int((i * 13) % cap_pages)) for i in range(rows)]
    )
    seqlens = torch.full((rows,), kv_len, dtype=torch.int32, device=device)
    active_width = torch.tensor([kv_len], dtype=torch.int32, device=device)

    plan_auto = scratch.plan_indexer_paged_scratch(
        scratch.B12XIndexerPagedScratchCaps(
            device=device,
            num_q_heads=num_heads,
            max_q_rows=rows,
            max_page_table_width=cap_pages,
            topk=topk,
            page_size=page_size,
            mode="decode",
            route="auto",
        )
    )
    if cap == (12, 1):
        assert plan_auto.layout.route == ("paged_fused" if rows <= 6 else "paged_tiled")

    out_auto = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores_auto = torch.empty((rows, topk), dtype=torch.float32, device=device)
    buf_auto = torch.zeros((plan_auto.layout.nbytes,), dtype=torch.uint8, device=device)
    bind_auto = plan_auto.bind(
        scratch=buf_auto,
        real_page_table=pt,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=num_heads,
    )
    _run_graph_replay(
        lambda: paged.index_topk_fp8(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=index_k_cache,
            binding=bind_auto,
            page_size=page_size,
            topk=topk,
            expected_num_q_heads=num_heads,
            out_indices=out_auto,
            out_scores=scores_auto,
            allow_transient_fold_buffers=False,
        ),
        poison=lambda: (out_auto.fill_(-1), scores_auto.fill_(float("nan"))),
    )

    plan_ref = scratch.plan_indexer_paged_scratch(
        scratch.B12XIndexerPagedScratchCaps(
            device=device,
            num_q_heads=num_heads,
            max_q_rows=rows,
            max_page_table_width=cap_pages,
            topk=topk,
            page_size=page_size,
            mode="decode",
            route="paged_tiled",
        )
    )
    out_ref = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores_ref = torch.empty((rows, topk), dtype=torch.float32, device=device)
    buf_ref = torch.zeros((plan_ref.layout.nbytes,), dtype=torch.uint8, device=device)
    bind_ref = plan_ref.bind(
        scratch=buf_ref,
        real_page_table=pt,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=num_heads,
    )
    paged.index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=index_k_cache,
        binding=bind_ref,
        page_size=page_size,
        topk=topk,
        expected_num_q_heads=num_heads,
        out_indices=out_ref,
        out_scores=scores_ref,
        allow_transient_fold_buffers=False,
    )
    torch.cuda.synchronize()
    assert torch.allclose(
        scores_auto.sort(dim=-1).values,
        scores_ref.sort(dim=-1).values,
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.parametrize(
    "num_heads,topk,rows", [(32, 2048, 384), (32, 2048, 512), (64, 512, 512)]
)
def test_sm121_prefill512_cuda_graph_parity(
    monkeypatch, num_heads: int, topk: int, rows: int
) -> None:
    monkeypatch.delenv("B12X_DSA_CONTIGUOUS_PREFILL_BLOCK_K", raising=False)
    device = require_b12x()
    cap = torch.cuda.get_device_capability(device)
    page_size = 64
    cap_pages = 256
    kv_len = 8192
    index_k_cache = _make_fp8_pool(cap_pages + 8, page_size, device)
    g = torch.Generator(device="cpu").manual_seed(201 + rows + num_heads)
    q_fp8 = (
        (torch.randn((rows, num_heads, 128), generator=g).clamp(-2, 2))
        .to(torch.float8_e4m3fn)
        .to(device)
    )
    weights = (
        torch.rand((rows, num_heads), generator=g, dtype=torch.float32) + 0.1
    ).to(device)
    pt = (
        torch.arange(cap_pages, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, cap_pages)
    )
    seqlens = torch.arange(
        kv_len - rows + 1, kv_len + 1, dtype=torch.int32, device=device
    )
    active_width = torch.tensor([kv_len], dtype=torch.int32, device=device)

    plan_auto = scratch.plan_indexer_paged_scratch(
        scratch.B12XIndexerPagedScratchCaps(
            device=device,
            num_q_heads=num_heads,
            max_q_rows=rows,
            max_page_table_width=cap_pages,
            topk=topk,
            page_size=page_size,
            mode="prefill",
            shared_page_table=True,
            route="auto",
        )
    )
    assert plan_auto.layout.route == "packed_contiguous"
    if cap == (12, 1):
        assert plan_auto.layout.prefill_block_k == 512

    out_auto = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores_auto = torch.empty((rows, topk), dtype=torch.float32, device=device)
    buf_auto = torch.zeros((plan_auto.layout.nbytes,), dtype=torch.uint8, device=device)
    bind_auto = plan_auto.bind(
        scratch=buf_auto,
        real_page_table=pt,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=num_heads,
        shared_page_table=True,
    )
    _run_graph_replay(
        lambda: paged.index_topk_fp8(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=index_k_cache,
            binding=bind_auto,
            page_size=page_size,
            topk=topk,
            expected_num_q_heads=num_heads,
            out_indices=out_auto,
            out_scores=scores_auto,
            allow_transient_fold_buffers=False,
        ),
        poison=lambda: (out_auto.fill_(-1), scores_auto.fill_(float("nan"))),
    )

    monkeypatch.setenv("B12X_DSA_CONTIGUOUS_PREFILL_BLOCK_K", "256")
    plan_256 = scratch.plan_indexer_paged_scratch(
        scratch.B12XIndexerPagedScratchCaps(
            device=device,
            num_q_heads=num_heads,
            max_q_rows=rows,
            max_page_table_width=cap_pages,
            topk=topk,
            page_size=page_size,
            mode="prefill",
            shared_page_table=True,
            route="auto",
        )
    )
    assert plan_256.layout.prefill_block_k == 256
    out_256 = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores_256 = torch.empty((rows, topk), dtype=torch.float32, device=device)
    buf_256 = torch.zeros((plan_256.layout.nbytes,), dtype=torch.uint8, device=device)
    bind_256 = plan_256.bind(
        scratch=buf_256,
        real_page_table=pt,
        cache_seqlens_int32=seqlens,
        active_width=active_width,
        expected_num_q_heads=num_heads,
        shared_page_table=True,
    )
    paged.index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=index_k_cache,
        binding=bind_256,
        page_size=page_size,
        topk=topk,
        expected_num_q_heads=num_heads,
        out_indices=out_256,
        out_scores=scores_256,
        allow_transient_fold_buffers=False,
    )
    torch.cuda.synchronize()
    assert torch.equal(scores_auto.sort(dim=-1).values, scores_256.sort(dim=-1).values)
