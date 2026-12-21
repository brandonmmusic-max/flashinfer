"""Contract and SM121 GPU parity tests for clamped_relu2 micro-to-dynamic thresholds."""

from __future__ import annotations

import pytest
import torch

from b12x.moe import fused_moe as fm
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.reference import (
    _apply_block_scales,
    _dequant_fp4,
    _e8m0_scales_to_float,
    _make_fp4_lut,
    compare_to_reference,
)
from b12x.moe.fused_moe._impl import SITU
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    validate_moe_decode_config,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from tests.experimental.b12x.conftest import require_b12x

_SM121 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
_SM120 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 0),
    sm_count=170,
    product_name="NVIDIA RTX PRO 6000 Blackwell",
)
_SM103 = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(10, 3),
    sm_count=160,
    product_name="NVIDIA B300",
)

_CLAMP_SCALE = 16.0
_ROUTED_SCALE = 3.16


def _make_query(
    *,
    num_experts: int = 512,
    hidden_size: int = 768,
    intermediate_size: int = 2048,
    num_tokens: int = 6,
    top_k: int = 10,
    activation: str = CLAMPED_RELU2,
    relu2_clamp_scale: float | None = _CLAMP_SCALE,
    prequantized_input: bool = False,
    deterministic_output: bool = False,
    output_layout: str = "token",
    apply_router_weight_on_input: bool = False,
    collect_activation_amax: bool = False,
    split_fc1_scales: bool = False,
    csf_inline_scales: bool = False,
    reserve_sms: int = 0,
    controls: dict | None = None,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation=activation,
        io_dtype="bfloat16",
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_tokens=num_tokens,
        top_k=top_k,
        routed_rows=num_tokens * top_k,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
        collect_activation_amax=collect_activation_amax,
        deterministic_output=deterministic_output,
        output_layout=output_layout,
        split_fc1_scales=split_fc1_scales,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        relu2_clamp_scale=relu2_clamp_scale if activation == CLAMPED_RELU2 else None,
        w13_layout="w13",
        weight_layouts=("qmma_repacked",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        prequantized_input=prequantized_input,
        csf_inline_scales=csf_inline_scales,
        reserve_sms=reserve_sms,
        controls=FrozenMapping(controls or {}),
    )


@pytest.mark.parametrize(
    ("intermediate_size", "expected_dynamic_min_m"),
    [
        (1024, 9),
        (1536, 9),
        (2048, 6),
        (3072, 3),
        (4096, 3),
    ],
)
@pytest.mark.parametrize("reserve_sms", (0, 12))
def test_sm121_clamped_relu2_micro_threshold_boundaries(
    intermediate_size: int, expected_dynamic_min_m: int, reserve_sms: int
):
    """SM121 routes wide BF16 clamped_relu2 decode from micro to grouped dynamic M16."""
    for num_tokens in range(1, 10):
        q = _make_query(
            intermediate_size=intermediate_size,
            num_tokens=num_tokens,
            reserve_sms=reserve_sms,
        )
        cfg = TUNING.default_config(q, _SM121)
        validate_moe_decode_config(q, cfg, _SM121)
        if num_tokens < expected_dynamic_min_m:
            assert cfg.backend == "micro", (
                f"I={intermediate_size} M={num_tokens} rsms={reserve_sms}: got {cfg}"
            )
        else:
            assert cfg.backend == "dynamic", (
                f"I={intermediate_size} M={num_tokens} rsms={reserve_sms}: got {cfg}"
            )
            assert cfg.dynamic_tile_m == 16
            assert cfg.dynamic_route_mode == "grouped"
            assert cfg.route_planner == "internal"
            assert cfg.max_active_clusters is None


def test_sm121_clamped_relu2_expert_count_and_hidden_size_guards():
    """Smaller expert counts promote I>=3072 at M=3..4; hidden_size < 768 stays micro."""
    for num_tokens, expected_backend in ((2, "micro"), (3, "dynamic"), (4, "dynamic")):
        q_e64 = _make_query(
            num_experts=64, intermediate_size=4096, num_tokens=num_tokens
        )
        cfg = TUNING.default_config(q_e64, _SM121)
        validate_moe_decode_config(q_e64, cfg, _SM121)
        assert cfg.backend == expected_backend
        if expected_backend == "dynamic":
            assert cfg.dynamic_tile_m == 16
            assert cfg.dynamic_route_mode == "grouped"

    for num_tokens in (1, 2, 3, 4):
        q_e64_i2048 = _make_query(
            num_experts=64, intermediate_size=2048, num_tokens=num_tokens
        )
        assert TUNING.default_config(q_e64_i2048, _SM121).backend == "micro"

    for intermediate_size, num_tokens in ((2048, 6), (2048, 8), (4096, 3), (4096, 8)):
        q_h512 = _make_query(
            hidden_size=512,
            intermediate_size=intermediate_size,
            num_tokens=num_tokens,
        )
        assert TUNING.default_config(q_h512, _SM121).backend == "micro"

        q_h1024 = _make_query(
            hidden_size=1024,
            intermediate_size=intermediate_size,
            num_tokens=num_tokens,
        )
        cfg_h1024 = TUNING.default_config(q_h1024, _SM121)
        validate_moe_decode_config(q_h1024, cfg_h1024, _SM121)
        assert cfg_h1024.backend == "dynamic"
        assert cfg_h1024.dynamic_tile_m == 16


@pytest.mark.parametrize("device", (_SM120, _SM103), ids=("sm120", "sm103"))
def test_non_sm121_clamped_relu2_defaults_unchanged(device: DeviceIdentity):
    """SM120 and SM103 keep tiny_decode through M<=8 for sparse clamped_relu2."""
    for intermediate_size in (1024, 2048, 3072, 4096):
        for num_tokens in range(1, 9):
            q = _make_query(
                intermediate_size=intermediate_size,
                num_tokens=num_tokens,
            )
            cfg = TUNING.default_config(q, device)
            validate_moe_decode_config(q, cfg, device)
            assert cfg.backend == "micro", (
                f"{device.product_name} I={intermediate_size} M={num_tokens}: {cfg}"
            )
        q9 = _make_query(intermediate_size=intermediate_size, num_tokens=9)
        cfg9 = TUNING.default_config(q9, device)
        assert cfg9.backend == "dynamic"
        assert cfg9.dynamic_tile_m == 16


def test_non_clamped_relu2_and_prequantized_defaults_unchanged():
    """SiLU/SiTU, MXFP8 prequantized inputs, and non-128-aligned shards are untouched."""
    for act in ("silu", SITU):
        for num_tokens in (1, 2, 3, 4):
            q = _make_query(
                num_experts=128,
                hidden_size=1024,
                intermediate_size=2048,
                num_tokens=num_tokens,
                top_k=8,
                activation=act,
                relu2_clamp_scale=None,
            )
            cfg = TUNING.default_config(q, _SM121)
            validate_moe_decode_config(q, cfg, _SM121)
            assert cfg.backend == "dynamic"
            assert cfg.dynamic_tile_m == 128

    for intermediate_size in (1024, 2048, 4096):
        for num_tokens in (2, 3, 4, 6, 8):
            q_mx = _make_query(
                intermediate_size=intermediate_size,
                num_tokens=num_tokens,
                prequantized_input=True,
            )
            cfg_mx = TUNING.default_config(q_mx, _SM121)
            validate_moe_decode_config(q_mx, cfg_mx, _SM121)
            assert cfg_mx.backend == "dynamic"
            assert cfg_mx.dynamic_tile_m == 32
            assert cfg_mx.dynamic_route_mode == "grouped"

    # Non-128-aligned shards retain micro through M<=8.
    q_tail = _make_query(intermediate_size=2080, num_tokens=8)
    assert TUNING.default_config(q_tail, _SM121).backend == "micro"

    # Explicit controls bypass the SM121 promotion.
    q_rq = _make_query(
        intermediate_size=4096,
        num_tokens=4,
        controls={"dynamic_work_source": "ready_queue"},
    )
    assert TUNING.default_config(q_rq, _SM121).backend == "micro"


def test_micro_remains_reachable_in_sm121_tuning_choices():
    """Autotuning and explicit overrides retain both micro and dynamic M16 candidates."""
    assert TUNING.candidate_contract_version >= 91
    for intermediate_size, num_tokens in ((2048, 6), (2048, 8), (4096, 3), (4096, 8)):
        q = _make_query(
            intermediate_size=intermediate_size,
            num_tokens=num_tokens,
        )
        choices = tuple(c for _, c in TUNING.choices(q, _SM121))
        backends = {c.backend for c in choices}
        assert "micro" in backends
        assert "dynamic" in backends
        assert any(
            c.backend == "dynamic"
            and c.dynamic_tile_m == 16
            and c.dynamic_route_mode == "grouped"
            for c in choices
        )
        micro_cfg = MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
        )
        validate_moe_decode_config(q, micro_cfg, _SM121)


def _dequant_fp32_clamped_relu2_reference(
    x_bf16: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_sf: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    clamp_scale: float,
) -> torch.Tensor:
    num_experts, intermediate, _ = w1_fp4.shape
    hidden = w2_fp4.shape[1]
    m = x_bf16.shape[0]
    device = x_bf16.device
    lut = _make_fp4_lut(device)
    out = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    active = [
        int(e) for e in torch.unique(topk_ids).tolist() if 0 <= int(e) < num_experts
    ]
    for eid in active:
        route_mask = topk_ids == eid
        token_mask = route_mask.any(dim=1)
        w1_deq = _apply_block_scales(
            _dequant_fp4(w1_fp4[eid], intermediate, hidden, lut),
            _e8m0_scales_to_float(w1_sf[eid]),
            intermediate,
            hidden,
            block_size=32,
        )
        w2_deq = _apply_block_scales(
            _dequant_fp4(w2_fp4[eid], hidden, intermediate, lut),
            _e8m0_scales_to_float(w2_sf[eid]),
            hidden,
            intermediate,
            block_size=32,
        )
        x_sel = x_bf16[token_mask].float()
        up = x_sel @ w1_deq.t()
        clamped = (
            (clamp_scale * torch.tanh(up / clamp_scale)).to(torch.bfloat16).float()
        )
        act = torch.relu(clamped).square()
        down = act @ w2_deq.t()
        rw = (topk_weights.float() * route_mask.float()).sum(dim=1)[token_mask]
        out[token_mask] += rw.unsqueeze(1) * down
    return out.to(torch.bfloat16)


@pytest.mark.parametrize(
    ("intermediate_size", "num_tokens", "expected_impl"),
    [
        (1024, 8, "micro"),
        (2048, 5, "micro"),
        (2048, 6, "dynamic"),
        (2048, 8, "dynamic"),
        (4096, 2, "micro"),
        (4096, 3, "dynamic"),
        (4096, 4, "dynamic"),
        (4096, 8, "dynamic"),
    ],
)
def test_gpu_sm121_clamped_relu2_default_parity_and_cuda_graph(
    intermediate_size: int,
    num_tokens: int,
    expected_impl: str,
):
    """Verify SM121 default selection, FP32 reference parity, and zero-alloc CUDA-graph replay."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-specific default threshold test")

    e, k, top_k = 512, 768, 10
    torch.manual_seed(4200 + intermediate_size + num_tokens)
    w1_fp4 = torch.randint(
        0, 256, (e, intermediate_size, k // 2), dtype=torch.uint8, device=device
    )
    w1_sf = torch.randint(
        115, 123, (e, intermediate_size, k // 32), dtype=torch.uint8, device=device
    )
    w2_fp4 = torch.randint(
        0, 256, (e, k, intermediate_size // 2), dtype=torch.uint8, device=device
    )
    w2_sf = torch.randint(
        115, 123, (e, k, intermediate_size // 32), dtype=torch.uint8, device=device
    )
    ones = torch.ones(e, dtype=torch.float32, device=device)

    weight_plan = fm.plan_weights(
        source=fm.PackedSource(format=fm.PackedSourceFormat.MXFP4_E8M0_K32),
        activation=fm.ActivationSpec(
            mode=fm.ActivationMode.A8,
            nonlinearity=CLAMPED_RELU2,
            io_dtype=torch.bfloat16,
            relu2_clamp_scale=_CLAMP_SCALE,
        ),
        geometry=fm.MoEGeometry(
            num_experts=e,
            hidden_size=k,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fm.prepare_weights(
        plan=weight_plan,
        weights=fm.PackedWeights(
            w13=w1_fp4.clone(),
            w13_block_scales=w1_sf.clone(),
            w13_global_scales=ones.clone(),
            w2=w2_fp4.clone(),
            w2_block_scales=w2_sf.clone(),
            w2_global_scales=ones.clone(),
        ),
    )

    x = torch.randn(num_tokens, k, dtype=torch.bfloat16, device=device) * 2.5
    logits = torch.randn(num_tokens, e, dtype=torch.float32, device=device)
    vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(vals, dim=-1).float() * _ROUTED_SCALE
    topk_ids = topk_ids.to(torch.int32)
    # Mask one full token to verify inactive-route zeroing under both backends.
    if num_tokens >= 3:
        topk_ids[-1, :] = -1

    output = torch.full(
        (num_tokens, k), float("nan"), dtype=torch.bfloat16, device=device
    )
    plan = fm.plan_execution(
        experts=experts,
        capacity=fm.ExecutionCapacity(max_tokens=num_tokens, top_k=top_k),
        routing=fm.RoutingSpec(),
    )

    def primer(state):
        sc = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        bd = state.bind(
            a=x,
            experts=experts,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(bd), owners=(sc, bd))

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare((plan.request(name="sm121-thresh", prepare_call=primer),))
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in plan.scratch_specs()
        )
        session.freeze()
        binding = fm.bind(
            plan,
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        assert binding.implementation == expected_impl
        if expected_impl == "dynamic":
            assert binding.execution_plan.execution.tile_m == 16

        fm.run(binding=binding)
        torch.cuda.synchronize()
        eager_out = output.clone()

        alloc_before = torch.cuda.memory_allocated(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fm.run(binding=binding)
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == alloc_before

        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == alloc_before
        graph_out = output.clone()

    assert torch.isfinite(graph_out).all()
    if num_tokens >= 3:
        assert torch.all(graph_out[-1] == 0)

    ref = _dequant_fp32_clamped_relu2_reference(
        x,
        w1_fp4,
        w1_sf,
        w2_fp4,
        w2_sf,
        topk_ids,
        topk_weights,
        clamp_scale=_CLAMP_SCALE,
    )
    metrics_eager = compare_to_reference(eager_out, ref)
    metrics_graph = compare_to_reference(graph_out, ref)
    assert metrics_eager.cos >= 0.9985, (
        f"I={intermediate_size} M={num_tokens}: {metrics_eager}"
    )
    assert metrics_graph.cos >= 0.9985, (
        f"I={intermediate_size} M={num_tokens}: {metrics_graph}"
    )
    # Non-deterministic BF16 atomic scatter-add across top_k routes varies by 1-2 ULPs.
    assert compare_to_reference(graph_out, eager_out).cos >= 0.9995
