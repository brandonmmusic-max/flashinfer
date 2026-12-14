# SPDX-License-Identifier: Apache-2.0
"""CPU and single-GPU 4-stream CUDA tests for asymmetric PCIe skip_rank."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import b12x.comm.pcie as pcie_api
from b12x.comm.pcie import (
    _collective_tuning,
    _oneshot_cute,
    _preparation as _pcie_preparation,
    _skip_rank,
    _twoshot_preparation,
    pcie_allreduce,
    pcie_oneshot,
)
from b12x.comm.pcie._skip_rank import (
    _normalize_bdf_for_sysfs,
    _proc_nvidia_visible_bdfs,
    _read_sysfs_link_width,
    negotiate_pcie_skip_rank,
    pull_shard_divisor,
    query_local_pcie_link_width,
    resolve_pcie_skip_rank,
    validate_skip_rank,
)
from b12x.comm.pcie.pcie_twoshot_bf16 import PCIeTwoShotBF16, _make_layout
from b12x.norm.mhc._split_lagged import (
    ClusterMhcAllReducePostYNorm,
    compile_cluster_allreduce_post_y_norm,
)
from b12x.preparation import FrozenMapping


def test_public_exports_include_skip_rank_helpers() -> None:
    assert pcie_api.query_local_pcie_link_width is query_local_pcie_link_width
    assert pcie_api.resolve_pcie_skip_rank is resolve_pcie_skip_rank


@pytest.mark.parametrize(
    ("widths", "expected"),
    [
        ([16, 16, 8, 16], 2),
        ([8, 16, 16, 16], 0),
        ([16, 16, 16, 8], 3),
        ([16, 16, 4, 16], 2),
        ([16, 16, 8, 16, 16, 16], 2),
        ([16, 16, 16, 16], -1),
        ([8, 8, 8, 8], -1),
        ([16, 8, 8, 16], -1),
        ([16, 16, 12, 16], -1),
        ([16, 16, 0, 16], -1),
        ([16, 8, 16], -1),
        ([16, 8], -1),
    ],
)
def test_resolve_pcie_skip_rank_auto_detection(
    monkeypatch: pytest.MonkeyPatch,
    widths: list[int],
    expected: int,
) -> None:
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "auto")
    assert resolve_pcie_skip_rank(len(widths), link_widths=widths) == expected


def test_resolve_pcie_skip_rank_tp3_twoshot_min_world_size_and_global_env_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "auto")
    assert resolve_pcie_skip_rank(3, link_widths=[16, 8, 16], min_world_size=3) == 1
    assert resolve_pcie_skip_rank(3, link_widths=[16, 16, 16], min_world_size=3) == -1
    assert resolve_pcie_skip_rank(2, link_widths=[16, 8], min_world_size=3) == -1
    assert resolve_pcie_skip_rank(3, skip_rank=1, min_world_size=3) == 1

    # Global B12X_PCIE_SKIP_RANK=2 must not crash communicators whose world_size
    # is smaller than min_world_size (for example TP2/TP3 auxiliary groups).
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "2")
    assert resolve_pcie_skip_rank(2) == -1
    assert resolve_pcie_skip_rank(3) == -1
    assert resolve_pcie_skip_rank(2, min_world_size=3) == -1
    assert resolve_pcie_skip_rank(3, min_world_size=3) == 2

    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "3")
    assert resolve_pcie_skip_rank(2, min_world_size=3) == -1
    with pytest.raises(ValueError, match="invalid PCIe skip_rank"):
        resolve_pcie_skip_rank(3, min_world_size=3)


def test_resolve_pcie_skip_rank_explicit_override_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "auto")
    assert resolve_pcie_skip_rank(4, link_widths=[16, 16, 16, 16], skip_rank=1) == 1
    assert resolve_pcie_skip_rank(4, link_widths=[16, 16, 8, 16], skip_rank=-1) == -1
    assert resolve_pcie_skip_rank(3, link_widths=[16, 8, 16], skip_rank=-1) == -1

    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "off")
    assert resolve_pcie_skip_rank(4, link_widths=[16, 16, 16, 16], skip_rank=2) == 2

    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "auto")
    with pytest.raises(ValueError, match="invalid PCIe skip_rank"):
        resolve_pcie_skip_rank(4, skip_rank=4)
    with pytest.raises(ValueError, match="invalid PCIe skip_rank"):
        resolve_pcie_skip_rank(4, skip_rank=-2)
    with pytest.raises(ValueError, match="invalid PCIe skip_rank"):
        resolve_pcie_skip_rank(3, skip_rank=1)
    with pytest.raises(TypeError, match="skip_rank must be an int"):
        resolve_pcie_skip_rank(4, skip_rank=True)
    with pytest.raises(ValueError, match="link_widths length"):
        resolve_pcie_skip_rank(4, link_widths=[16, 16, 8])


@pytest.mark.parametrize(
    "disabled_value", ["-1", "off", "none", "false", "disabled", "OFF"]
)
def test_resolve_pcie_skip_rank_env_disable(
    monkeypatch: pytest.MonkeyPatch,
    disabled_value: str,
) -> None:
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", disabled_value)
    assert resolve_pcie_skip_rank(4, link_widths=[16, 16, 8, 16]) == -1


def test_resolve_pcie_skip_rank_env_explicit_and_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "0")
    assert resolve_pcie_skip_rank(4, link_widths=[16, 16, 16, 16]) == 0

    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "2")
    assert resolve_pcie_skip_rank(4, link_widths=[16, 16, 16, 16]) == 2

    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "")
    assert resolve_pcie_skip_rank(4, link_widths=[16, 16, 8, 16]) == 2

    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "invalid")
    with pytest.raises(ValueError, match="unrecognized B12X_PCIE_SKIP_RANK"):
        resolve_pcie_skip_rank(4, link_widths=[16, 16, 8, 16])

    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "5")
    with pytest.raises(ValueError, match="invalid PCIe skip_rank"):
        resolve_pcie_skip_rank(4, link_widths=[16, 16, 8, 16])


def test_sysfs_and_procfs_link_width_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    proc_root = tmp_path / "proc_gpus"
    sys_pci = tmp_path / "sys_pci"
    gpus = [
        ("0000:01:00.0", "GPU-aaaa", 16),
        ("0000:41:00.0", "GPU-bbbb", 16),
        ("0000:81:00.0", "GPU-cccc", 8),
        ("0000:c1:00.0", "GPU-dddd", 16),
    ]
    for bdf, uuid, width in gpus:
        pdir = proc_root / bdf
        pdir.mkdir(parents=True)
        (pdir / "information").write_text(
            f"Model: Test GPU\nGPU UUID: {uuid}\n", encoding="ascii"
        )
        sdir = sys_pci / bdf
        sdir.mkdir(parents=True)
        (sdir / "current_link_width").write_text(f"{width}\n", encoding="ascii")

    monkeypatch.setattr(_skip_rank, "_PROC_NVIDIA_GPUS", proc_root)
    monkeypatch.setattr(_skip_rank, "_SYS_PCI_DEVICES", sys_pci)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "auto")

    assert _normalize_bdf_for_sysfs("00000000:81:00.0") == "0000:81:00.0"
    assert _read_sysfs_link_width("0000:81:00.0") == 8

    # Numeric indices require CUDA_DEVICE_ORDER=PCI_BUS_ID for procfs ordering.
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert _proc_nvidia_visible_bdfs() is None

    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert _proc_nvidia_visible_bdfs() == [g[0] for g in gpus]
    assert [query_local_pcie_link_width(i) for i in range(4)] == [16, 16, 8, 16]
    assert resolve_pcie_skip_rank(4) == 2

    # Exact GPU UUID matching works regardless of CUDA_DEVICE_ORDER.
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-cccc,GPU-aaaa,GPU-bbbb,GPU-dddd")
    assert [query_local_pcie_link_width(i) for i in range(4)] == [8, 16, 16, 16]
    assert resolve_pcie_skip_rank(4) == 0

    # Abbreviated UUID prefixes and MIG tokens must not loosely match procfs.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-ccc")
    assert _proc_nvidia_visible_bdfs() is None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-GPU-cccc/0/0")
    assert _proc_nvidia_visible_bdfs() is None

    # NVIDIA_VISIBLE_DEVICES filtering.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "none")
    assert _proc_nvidia_visible_bdfs() == []
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "0,2")
    assert _proc_nvidia_visible_bdfs() is None
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "GPU-cccc")
    assert _proc_nvidia_visible_bdfs() == ["0000:81:00.0"]
    # Out-of-order NVIDIA_VISIBLE_DEVICES UUIDs must sort by PCI BDF under
    # CUDA_DEVICE_ORDER=PCI_BUS_ID to match CUDA's ordinal ordering.
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "GPU-dddd,GPU-cccc,GPU-aaaa")
    assert _proc_nvidia_visible_bdfs() == [
        "0000:01:00.0",
        "0000:81:00.0",
        "0000:c1:00.0",
    ]
    assert [query_local_pcie_link_width(i) for i in range(3)] == [16, 8, 16]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    assert _proc_nvidia_visible_bdfs() == [
        "0000:01:00.0",
        "0000:81:00.0",
        "0000:c1:00.0",
    ]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _proc_nvidia_visible_bdfs() == []
    assert resolve_pcie_skip_rank(4) == -1


def test_validate_skip_rank_and_pull_shard_divisor_helpers() -> None:
    assert validate_skip_rank(-1, 2) == -1
    assert validate_skip_rank(0, 4) == 0
    assert validate_skip_rank(1, 3, min_world_size=3) == 1
    with pytest.raises(TypeError, match="custom skip_rank must be an int"):
        validate_skip_rank(True, 4, label="custom skip_rank")
    with pytest.raises(TypeError, match="skip_rank must be an int"):
        validate_skip_rank(None, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid custom skip_rank"):
        validate_skip_rank(1, 3, min_world_size=4, label="custom skip_rank")

    assert pull_shard_divisor(4, 2, transport="pull") == 3
    assert pull_shard_divisor(3, 1, transport="pull") == 2
    assert pull_shard_divisor(4, -1, transport="pull") == 4
    assert pull_shard_divisor(4, 2, transport="push") == 4
    assert pull_shard_divisor(4, 4, transport="pull") == 4


def test_query_local_pcie_link_width_resolves_bare_cuda_device_to_current_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_ordinals: list[int] = []

    def fake_props(ordinal: int):
        seen_ordinals.append(int(ordinal))
        return SimpleNamespace(pci_domain_id=0, pci_bus_id=0x81, pci_device_id=0)

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)
    monkeypatch.setattr(
        _skip_rank,
        "_read_sysfs_link_width",
        lambda bdf: 8 if bdf == "0000:81:00.0" else 0,
    )

    assert query_local_pcie_link_width("cuda") == 8
    assert query_local_pcie_link_width(torch.device("cuda")) == 8
    assert seen_ordinals == [2, 2]

    # When CUDA is uninitialized, bare "cuda" resolves to ordinal 0 without initializing CUDA.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        _skip_rank,
        "_proc_nvidia_visible_bdfs",
        lambda: ["0000:81:00.0", "0000:01:00.0"],
    )
    assert query_local_pcie_link_width("cuda") == 8
    assert query_local_pcie_link_width(torch.device("cuda")) == 8


def test_query_local_pcie_link_width_live_host_sysfs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proc_root = Path("/proc/driver/nvidia/gpus")
    if not proc_root.is_dir():
        pytest.skip("requires /proc/driver/nvidia/gpus on a Linux NVIDIA host")
    was_initialized = torch.cuda.is_initialized()
    if was_initialized:
        if torch.cuda.device_count() <= 0:
            pytest.skip("no visible CUDA devices")
        width = query_local_pcie_link_width(0)
        if width == 0:
            pytest.skip("sysfs current_link_width unavailable on this host")
        assert width > 0
        return

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    visible = _proc_nvidia_visible_bdfs()
    if not visible:
        pytest.skip("no physical NVIDIA GPUs listed under /proc/driver/nvidia/gpus")
    widths = [query_local_pcie_link_width(i) for i in range(len(visible))]
    if all(w == 0 for w in widths):
        pytest.skip("sysfs current_link_width unavailable on this host")
    assert all(w > 0 for w in widths)
    assert not torch.cuda.is_initialized()


def test_negotiate_pcie_skip_rank_uniform_mismatch_and_coordinated_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "auto")
    monkeypatch.setattr(_skip_rank, "query_local_pcie_link_width", lambda _dev: 16)

    monkeypatch.setattr(
        pcie_oneshot,
        "_broadcast_gather_object",
        lambda _obj, _group: [
            (16, None, None),
            (16, None, None),
            (8, None, None),
            (16, None, None),
        ],
    )
    assert (
        negotiate_pcie_skip_rank(device="cuda:0", exchange_group=object(), world_size=4)
        == 2
    )

    monkeypatch.setattr(
        pcie_oneshot,
        "_broadcast_gather_object",
        lambda _obj, _group: [
            (16, None, None),
            (16, None, None),
            (16, None, None),
            (16, None, None),
        ],
    )
    assert (
        negotiate_pcie_skip_rank(device="cuda:0", exchange_group=object(), world_size=4)
        == -1
    )

    # TP3 two-shot negotiation with min_world_size=3.
    monkeypatch.setattr(
        pcie_oneshot,
        "_broadcast_gather_object",
        lambda _obj, _group: [(16, None, None), (8, None, None), (16, None, None)],
    )
    assert (
        negotiate_pcie_skip_rank(
            device="cuda:0", exchange_group=object(), world_size=3, min_world_size=3
        )
        == 1
    )

    # Explicit skip_rank still gathers across exchange_group and rejects cross-rank mismatch.
    gathered_payloads: list[object] = []

    def gather_explicit_mismatch(obj, _group):
        gathered_payloads.append(obj)
        return [obj, (0, 2, None), (0, 2, None), (0, 2, None)]

    monkeypatch.setattr(
        pcie_oneshot, "_broadcast_gather_object", gather_explicit_mismatch
    )
    with pytest.raises(
        RuntimeError, match="PCIe skip_rank override differs across ranks"
    ):
        negotiate_pcie_skip_rank(
            device="cuda:0", exchange_group=object(), world_size=4, skip_rank=1
        )
    assert gathered_payloads == [(0, 1, None)]

    # Invalid local env must enter _broadcast_gather_object before raising so peers never hang.
    gathered_payloads.clear()
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "bogus")

    def gather_invalid_env(obj, _group):
        gathered_payloads.append(obj)
        return [obj, (16, None, None), (8, None, None), (16, None, None)]

    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", gather_invalid_env)
    with pytest.raises(ValueError, match="invalid PCIe skip_rank configuration"):
        negotiate_pcie_skip_rank(device="cuda:0", exchange_group=object(), world_size=4)
    assert len(gathered_payloads) == 1
    assert gathered_payloads[0][2] is not None

    # Global B12X_PCIE_SKIP_RANK=2 on TP2 gathers cleanly and returns -1 without crashing.
    gathered_payloads.clear()
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "2")

    def gather_tp2(obj, _group):
        gathered_payloads.append(obj)
        return [obj, (0, -1, None)]

    monkeypatch.setattr(pcie_oneshot, "_broadcast_gather_object", gather_tp2)
    assert (
        negotiate_pcie_skip_rank(device="cuda:0", exchange_group=object(), world_size=2)
        == -1
    )
    assert gathered_payloads == [(0, -1, None)]


def test_oneshot_launch_and_process_key_skip_rank_semantics() -> None:
    rsag_launch = _oneshot_cute._OneshotLaunch(
        "bfloat16",
        world_size=4,
        rank=0,
        stage_input=True,
        device_slot_selection=True,
        slot_bias=0,
        transport="remote_push_rsag",
        threads=256,
        skip_rank=2,
    )
    assert rsag_launch._skip_rank == 2

    full_launch = _oneshot_cute._OneshotLaunch(
        "bfloat16",
        world_size=4,
        rank=0,
        stage_input=True,
        device_slot_selection=True,
        slot_bias=0,
        transport="remote_push_full",
        threads=256,
        skip_rank=2,
    )
    assert full_launch._skip_rank == -1

    key_rsag_default = _oneshot_cute._oneshot_process_key(
        "bfloat16", 4, 0, True, True, 0, "remote_push_rsag", 256, 0, skip_rank=-1
    )
    key_rsag_skip = _oneshot_cute._oneshot_process_key(
        "bfloat16", 4, 0, True, True, 0, "remote_push_rsag", 256, 0, skip_rank=2
    )
    assert key_rsag_default != key_rsag_skip
    assert key_rsag_skip[-1] == 2

    key_full_default = _oneshot_cute._oneshot_process_key(
        "bfloat16", 4, 0, True, True, 0, "remote_push_full", 256, 0, skip_rank=-1
    )
    key_full_skip = _oneshot_cute._oneshot_process_key(
        "bfloat16", 4, 0, True, True, 0, "remote_push_full", 256, 0, skip_rank=2
    )
    assert key_full_default == key_full_skip

    with pytest.raises(ValueError, match="invalid oneshot skip_rank"):
        _oneshot_cute._OneshotLaunch(
            "bfloat16",
            world_size=4,
            rank=0,
            stage_input=True,
            device_slot_selection=True,
            slot_bias=0,
            transport="remote_push_rsag",
            threads=256,
            skip_rank=4,
        )


def _write_fake_proc_sysfs(root: Path, widths: list[int]) -> tuple[Path, Path]:
    proc_root = root / "proc_gpus"
    sys_pci = root / "sys_pci"
    for idx, width in enumerate(widths):
        bdf = f"0000:{(idx + 1) * 0x20:02x}:00.0"
        pdir = proc_root / bdf
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "information").write_text(
            f"Model: Test GPU\nGPU UUID: GPU-{idx:04x}\n", encoding="ascii"
        )
        sdir = sys_pci / bdf
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "current_link_width").write_text(f"{width}\n", encoding="ascii")
    return proc_root, sys_pci


def _gloo_negotiate_rank(
    rank: int,
    init_file: str,
    asym_proc: str,
    asym_sys: str,
    sym_proc: str,
    sym_sys: str,
    out_dir: str,
) -> None:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    os.environ.pop("NVIDIA_VISIBLE_DEVICES", None)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        # Case (a): asymmetric [16, 16, 8, 16] -> every rank resolves 2.
        _skip_rank._PROC_NVIDIA_GPUS = Path(asym_proc)
        _skip_rank._SYS_PCI_DEVICES = Path(asym_sys)
        os.environ["B12X_PCIE_SKIP_RANK"] = "auto"
        asym_result = negotiate_pcie_skip_rank(
            device=f"cuda:{rank}",
            exchange_group=dist.group.WORLD,
            world_size=4,
        )

        # Case (b): symmetric [16, 16, 16, 16] -> every rank resolves -1.
        _skip_rank._PROC_NVIDIA_GPUS = Path(sym_proc)
        _skip_rank._SYS_PCI_DEVICES = Path(sym_sys)
        sym_result = negotiate_pcie_skip_rank(
            device=f"cuda:{rank}",
            exchange_group=dist.group.WORLD,
            world_size=4,
        )

        # Case (c): rank 2 sets an invalid override; all 4 ranks must raise cleanly without deadlock.
        _skip_rank._PROC_NVIDIA_GPUS = Path(asym_proc)
        _skip_rank._SYS_PCI_DEVICES = Path(asym_sys)
        os.environ["B12X_PCIE_SKIP_RANK"] = "99" if rank == 2 else "auto"
        err_type = None
        err_msg = None
        try:
            negotiate_pcie_skip_rank(
                device=f"cuda:{rank}",
                exchange_group=dist.group.WORLD,
                world_size=4,
            )
        except Exception as exc:
            err_type = type(exc).__name__
            err_msg = str(exc)

        payload = {
            "rank": rank,
            "asym": asym_result,
            "sym": sym_result,
            "err_type": err_type,
            "err_msg": err_msg,
            "cuda_initialized": torch.cuda.is_initialized(),
        }
        (Path(out_dir) / f"rank_{rank}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    finally:
        dist.destroy_process_group()


def test_negotiate_pcie_skip_rank_real_gloo_process_group(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("requires torch.distributed Gloo backend")
    asym_proc, asym_sys = _write_fake_proc_sysfs(tmp_path / "asym", [16, 16, 8, 16])
    sym_proc, sym_sys = _write_fake_proc_sysfs(tmp_path / "sym", [16, 16, 16, 16])
    init_file = tmp_path / "gloo_init"
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    # Keep spawned CPU Gloo child processes free of inherited CUDA visibility so
    # module import checks never initialize CUDA contexts inside the child processes.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    mp.spawn(
        _gloo_negotiate_rank,
        args=(
            str(init_file),
            str(asym_proc),
            str(asym_sys),
            str(sym_proc),
            str(sym_sys),
            str(out_dir),
        ),
        nprocs=4,
        join=True,
    )

    for rank in range(4):
        result = json.loads((out_dir / f"rank_{rank}.json").read_text(encoding="utf-8"))
        assert result["asym"] == 2
        assert result["sym"] == -1
        assert result["err_type"] == "ValueError"
        assert "invalid PCIe skip_rank configuration" in result["err_msg"]
        assert "rank 2:" in result["err_msg"]
        assert result["cuda_initialized"] is False


def test_pcie_allreduce_keeps_twoshot_symmetric_and_preserves_oneshot_skip_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _run_factory(*, world_size: int, runtime_skip_rank: int):
        seen_twoshot_kwargs: list[dict[str, object]] = []
        runtime = SimpleNamespace(
            rank=0,
            world_size=world_size,
            device=torch.device("cuda", 0),
            skip_rank=runtime_skip_rank,
            close=lambda: None,
        )
        twoshot_runtime = SimpleNamespace(
            rank=0,
            world_size=world_size,
            device=torch.device("cuda", 0),
            skip_rank=-1,
            close=lambda: None,
        )
        monkeypatch.setattr(
            pcie_allreduce.dist, "get_world_size", lambda group: world_size
        )
        monkeypatch.setattr(
            pcie_allreduce.PCIeOneshotAllReducePool,
            "from_exchange_group",
            lambda **kwargs: runtime,
        )
        monkeypatch.setattr(
            pcie_allreduce.PCIeAllReduce, "_maybe_island_rs", lambda **kwargs: None
        )
        monkeypatch.setattr(
            pcie_allreduce, "_bf16_twoshot_supported", lambda **kwargs: True
        )

        def _fake_twoshot_from_exchange_group(**kwargs):
            seen_twoshot_kwargs.append(dict(kwargs))
            return twoshot_runtime

        monkeypatch.setattr(
            pcie_allreduce.PCIeTwoShotBF16,
            "from_exchange_group",
            _fake_twoshot_from_exchange_group,
        )
        ar = pcie_allreduce.PCIeAllReduce.from_exchange_group(
            exchange_group=object(),
            device="cuda:0",
            single_channel=True,
        )
        return ar, seen_twoshot_kwargs

    # PCIeAllReduce must never forward skip_rank into PCIeTwoShotBF16 on TP3 or TP4
    # (two-shot pull skip_rank is explicit opt-in only), while exposing oneshot skip_rank.
    ar_tp3, tp3_kwargs = _run_factory(world_size=3, runtime_skip_rank=-1)
    assert len(tp3_kwargs) == 1
    assert "skip_rank" not in tp3_kwargs[0]
    assert ar_tp3.skip_rank == -1
    assert ar_tp3._bf16_twoshot.skip_rank == -1

    ar_tp4, tp4_kwargs = _run_factory(world_size=4, runtime_skip_rank=2)
    assert len(tp4_kwargs) == 1
    assert "skip_rank" not in tp4_kwargs[0]
    assert ar_tp4.skip_rank == 2
    assert ar_tp4._bf16_twoshot.skip_rank == -1

    ar_tp4_sym, tp4_sym_kwargs = _run_factory(world_size=4, runtime_skip_rank=-1)
    assert len(tp4_sym_kwargs) == 1
    assert "skip_rank" not in tp4_sym_kwargs[0]
    assert ar_tp4_sym.skip_rank == -1


def test_pcie_twoshot_bf16_from_exchange_group_explicit_opt_in_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.comm.pcie import pcie_twoshot_bf16 as ts_mod

    contracts_seen: list[tuple[object, ...]] = []
    fake_ipc = SimpleNamespace(cudaSetDevice=lambda _idx: None)

    monkeypatch.setattr(ts_mod.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        ts_mod,
        "_run_collective_preallocation_setup",
        lambda *, setup, **kwargs: setup(),
    )
    monkeypatch.setattr(ts_mod, "_require_full_grid_residency", lambda **kwargs: None)
    monkeypatch.setattr(
        ts_mod,
        "_require_collective_contract",
        lambda *, contract, **kwargs: contracts_seen.append(contract),
    )

    # Even with B12X_PCIE_SKIP_RANK set, default PCIeTwoShotBF16 stays symmetric (-1).
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "2")
    monkeypatch.setattr(ts_mod.dist, "get_world_size", lambda group: 4)
    rt_default_tp4 = PCIeTwoShotBF16.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 0),
        max_rows=384,
        row_elems=64,
        ipc=fake_ipc,
        lazy=True,
    )
    assert rt_default_tp4.skip_rank == -1
    assert (
        rt_default_tp4._pack_stride
        == _make_layout(384, 64, 4, skip_rank=-1).pack_stride
    )
    assert contracts_seen[-1][2] == -1

    # Explicit opt-in skip_rank >= 0 works on TP4 and TP3 and enters the collective contract.
    rt_explicit_tp4 = PCIeTwoShotBF16.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 0),
        max_rows=384,
        row_elems=64,
        ipc=fake_ipc,
        lazy=True,
        skip_rank=2,
    )
    assert rt_explicit_tp4.skip_rank == 2
    assert (
        rt_explicit_tp4._pack_stride
        == _make_layout(384, 64, 4, skip_rank=2).pack_stride
    )
    assert contracts_seen[-1][2] == 2

    monkeypatch.setattr(ts_mod.dist, "get_world_size", lambda group: 3)
    rt_default_tp3 = PCIeTwoShotBF16.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 0),
        max_rows=384,
        row_elems=64,
        ipc=fake_ipc,
        lazy=True,
    )
    assert rt_default_tp3.skip_rank == -1

    rt_explicit_tp3 = PCIeTwoShotBF16.from_exchange_group(
        exchange_group=object(),
        device=torch.device("cuda", 0),
        max_rows=384,
        row_elems=64,
        ipc=fake_ipc,
        lazy=True,
        skip_rank=1,
    )
    assert rt_explicit_tp3.skip_rank == 1
    assert (
        rt_explicit_tp3._pack_stride
        == _make_layout(384, 64, 3, skip_rank=1).pack_stride
    )
    assert contracts_seen[-1][2] == 1

    # Invalid explicit skip_rank is rejected during collective argument validation.
    with pytest.raises(ValueError, match="invalid PCIeTwoShotBF16 skip_rank"):
        PCIeTwoShotBF16.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 0),
            max_rows=384,
            row_elems=64,
            ipc=fake_ipc,
            lazy=True,
            skip_rank=3,
        )
    with pytest.raises(TypeError, match="PCIeTwoShotBF16 skip_rank must be an int"):
        PCIeTwoShotBF16.from_exchange_group(
            exchange_group=object(),
            device=torch.device("cuda", 0),
            max_rows=384,
            row_elems=64,
            ipc=fake_ipc,
            lazy=True,
            skip_rank=True,
        )


def test_initialize_native_runtime_surfaces_state_lookup_error() -> None:
    class _BrokenStateExt:
        def init_custom_ar(self, signal_ptrs, rank_data, rank):
            return 7

        def _state(self, ptr):
            raise RuntimeError(f"broken state lookup for handle {ptr}")

    runtime = object.__new__(pcie_oneshot.PCIeOneshotAllReduce)
    runtime.device = torch.device("cpu")
    runtime.rank = 0
    runtime.rank_data_bytes = 64
    runtime._signal_ptrs = (0, 0, 0, 0)
    runtime._ext = _BrokenStateExt()
    runtime._pending_eager_ptrs = None
    runtime.skip_rank = 2

    err = runtime._initialize_native_runtime()
    assert isinstance(err, RuntimeError)
    assert "broken state lookup for handle 7" in str(err)


def test_plain_launch_config_preserves_default_geometry_with_skip_rank() -> None:
    def _make_state(*, skip_rank: int):
        return SimpleNamespace(
            world_size=4,
            rank=0,
            plain_remote_push_region_packs=0,
            plain_payload_ready_region_packs=16,
            eager_tables=(1, 2),
            eager_buffer_bytes=2 << 20,
            skip_rank=skip_rank,
            transport_policy=(False, True, True, True, True),
        )

    small_inp = torch.empty((16 * 1024,), dtype=torch.bfloat16)  # 32 KiB
    medium_inp = torch.empty((32 * 1024,), dtype=torch.bfloat16)  # 64 KiB
    large_inp = torch.empty((512 * 1024,), dtype=torch.bfloat16)  # 1 MiB

    for inp, expected_threads in (
        (small_inp, 256),
        (medium_inp, 256),
        (large_inp, 512),
    ):
        sym = pcie_oneshot._CuTeOneshotBackend._plain_launch_config(
            _make_state(skip_rank=-1),
            inp,
            graph_channel=True,
        )
        asym = pcie_oneshot._CuTeOneshotBackend._plain_launch_config(
            _make_state(skip_rank=2),
            inp,
            graph_channel=True,
        )
        assert sym == ("remote_push_rsag", expected_threads, 16)
        assert asym == sym

    fake_cuda_medium = SimpleNamespace(
        numel=lambda: 32 * 1024,
        element_size=lambda: 2,
        dtype=torch.bfloat16,
        device=torch.device("cuda", 0),
        shape=(32 * 1024,),
    )
    plan = pcie_oneshot._CuTeOneshotBackend._plain_graph_plan(
        _make_state(skip_rank=2),
        fake_cuda_medium,
    )
    assert plan.transport == "remote_push_rsag"
    assert (plan.threads, plan.blocks) == (256, 16)
    assert plan.skip_rank == 2


def test_twoshot_bf16_layout_and_metadata_skip_rank() -> None:
    sym_layout = _make_layout(max_rows=384, row_elems=64, world_size=4, skip_rank=-1)
    asym_layout = _make_layout(max_rows=384, row_elems=64, world_size=4, skip_rank=2)
    assert asym_layout.pack_stride > sym_layout.pack_stride
    assert asym_layout.pack_stride == ((384 * 8 + 2) // 3 + 15) // 16 * 16

    tp3_layout = _make_layout(max_rows=384, row_elems=64, world_size=3, skip_rank=1)
    assert tp3_layout.pack_stride == ((384 * 8 + 1) // 2 + 15) // 16 * 16

    runtime = PCIeTwoShotBF16._from_prepared_factory(
        rank=0,
        world_size=4,
        device=torch.device("cpu"),
        signal_ptrs=(0, 0, 0, 0),
        staging_ptrs=((0, 0), (0, 0), (0, 0), (0, 0)),
        owned_buffers=(),
        ipc=None,
        exchange_group=None,
        max_rows=384,
        row_elems=64,
        pack_stride=asym_layout.pack_stride,
        reduced_offset=asym_layout.reduced_offset,
        slot_bytes=asym_layout.slot_bytes,
        signal_bytes=asym_layout.signal_bytes,
        slab_bytes=asym_layout.slab_bytes,
        lazy=True,
        allocated=False,
        skip_rank=2,
    )
    assert runtime.lazy_storage_key() == "pcie_twoshot_bf16:4:384:64:skip2"

    pull_query = _twoshot_preparation.query_from_metadata(
        runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        shape=(128, 64),
        dtype=torch.bfloat16,
        transport="pull",
    )
    assert pull_query.call["skip_rank"] == 2

    push_query = _twoshot_preparation.query_from_metadata(
        runtime,
        surface="PCIeTwoShotBF16.all_reduce",
        shape=(128, 64),
        dtype=torch.bfloat16,
        transport="push",
    )
    assert "skip_rank" not in push_query.call

    # A symmetric-sized runtime cannot fit an asymmetric pull at full max_rows.
    sym_runtime = PCIeTwoShotBF16._from_prepared_factory(
        rank=0,
        world_size=4,
        device=torch.device("cpu"),
        signal_ptrs=(0, 0, 0, 0),
        staging_ptrs=((0, 0), (0, 0), (0, 0), (0, 0)),
        owned_buffers=(),
        ipc=None,
        exchange_group=None,
        max_rows=384,
        row_elems=64,
        pack_stride=sym_layout.pack_stride,
        reduced_offset=sym_layout.reduced_offset,
        slot_bytes=sym_layout.slot_bytes,
        signal_bytes=sym_layout.signal_bytes,
        slab_bytes=sym_layout.slab_bytes,
        lazy=True,
        allocated=False,
        skip_rank=-1,
    )
    with pytest.raises(ValueError, match="staging capacity exceeded"):
        _twoshot_preparation.query_from_metadata(
            sym_runtime,
            surface="PCIeTwoShotBF16.all_reduce",
            shape=(384, 64),
            dtype=torch.bfloat16,
            transport="pull",
            skip_rank=2,
        )


def test_collective_tuning_propagates_skip_rank_and_splits_buckets() -> None:
    base_call = FrozenMapping(
        {
            "dtype": "bfloat16",
            "stage_input": True,
            "transport": "remote_push_full",
            "threads": 256,
            "blocks": 16,
            "eager_threads": 256,
            "eager_blocks": 16,
            "size_packs": 4096,
            "remote_push_region_packs": 4096,
            "payload_ready_region_packs": 4096,
        }
    )
    setup = FrozenMapping(
        {
            "shape": (4, 8192),
            "eager_buffer_bytes": 1 << 20,
            "eager_storage_shards": 16,
            "registered": False,
            "payload_ready_max_blocks": 64,
            "transport_policy": (False, True, True, True, True),
            "sentinel_supported": True,
            "variants": ((False, 0), (True, 0), (True, 1)),
        }
    )
    native_query = _pcie_preparation.PcieQuery(
        surface="OneshotAllReduce.all_reduce",
        world_size=4,
        rank=0,
        topology="pcie",
        call=base_call,
        setup=setup,
    )
    runtime_asym = SimpleNamespace(skip_rank=2)
    alts = _collective_tuning.oneshot_alternatives(native_query, runtime_asym)
    assert alts["remote_push_rsag"][0].call["skip_rank"] == 2
    assert "skip_rank" not in alts["remote_push_full"][0].call
    assert "skip_rank" not in alts["pull"][0].call

    def _make_collective_query(skip_rank: int | None):
        rsag_call = dict(base_call)
        rsag_call["transport"] = "remote_push_rsag"
        if skip_rank is not None:
            rsag_call["skip_rank"] = skip_rank
        return _collective_tuning.CollectiveQuery(
            operation="all_reduce",
            world_size=4,
            rank=0,
            alternatives=FrozenMapping(
                {
                    "remote_push_rsag": FrozenMapping(
                        {
                            "surface": "OneshotAllReduce.all_reduce",
                            "world_size": 4,
                            "rank": 0,
                            "topology": "pcie",
                            "call": FrozenMapping(rsag_call),
                            "setup": setup,
                        }
                    )
                }
            ),
            default=_collective_tuning.CollectiveConfig(
                implementation="remote_push_rsag", threads=256, blocks=16
            ),
            inplace=False,
        )

    assert _collective_tuning._bucket(
        _make_collective_query(None)
    ) != _collective_tuning._bucket(_make_collective_query(2))


def test_cluster_mhc_allreduce_post_y_norm_skip_rank_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default skip_rank must stay -1 and never perform unnegotiated local guessing.
    monkeypatch.setenv("B12X_PCIE_SKIP_RANK", "2")
    default_kernel = ClusterMhcAllReducePostYNorm(
        hidden=4096,
        world_size=4,
        rank=2,
        norm_eps=1e-6,
        norm_is_bf16=True,
        cluster_size=4,
        transport="rsag",
    )
    assert default_kernel.skip_rank == -1

    rsag_kernel = ClusterMhcAllReducePostYNorm(
        hidden=4096,
        world_size=4,
        rank=2,
        norm_eps=1e-6,
        norm_is_bf16=True,
        cluster_size=4,
        transport="rsag",
        skip_rank=2,
    )
    assert rsag_kernel.skip_rank == 2

    oneshot_kernel = ClusterMhcAllReducePostYNorm(
        hidden=4096,
        world_size=4,
        rank=2,
        norm_eps=1e-6,
        norm_is_bf16=True,
        cluster_size=4,
        transport="oneshot",
        skip_rank=2,
    )
    assert oneshot_kernel.skip_rank == -1

    with pytest.raises(ValueError, match="invalid PCIe skip_rank"):
        ClusterMhcAllReducePostYNorm(
            hidden=4096,
            world_size=2,
            rank=0,
            norm_eps=1e-6,
            norm_is_bf16=True,
            cluster_size=4,
            transport="rsag",
            skip_rank=1,
        )

    with pytest.raises(TypeError, match="skip_rank must be an int"):
        ClusterMhcAllReducePostYNorm(
            hidden=4096,
            world_size=4,
            rank=0,
            norm_eps=1e-6,
            norm_is_bf16=True,
            cluster_size=4,
            transport="rsag",
            skip_rank=None,  # type: ignore[arg-type]
        )

    import inspect

    sig = inspect.signature(compile_cluster_allreduce_post_y_norm)
    assert sig.parameters["skip_rank"].default == -1


# ---------------------------------------------------------------------------
# Live single-GPU 4-stream SM120/SM121 CUDA parity and CUDA-graph tests
# ---------------------------------------------------------------------------


def _has_sm12x_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return (major, minor) in {(12, 0), (12, 1)}


def _canonical_bf16_sum(
    xs: list[torch.Tensor],
    addends: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Canonical 0..W-1 FP32 sum rounded to BF16 matching Lamport +0.0->-0.0 sentinel encoding."""
    acc = None
    for rank, x in enumerate(xs):
        term = x if addends is None else (x + addends[rank])
        bits = term.view(torch.uint16)
        encoded = torch.where(
            bits == 0,
            torch.tensor(0x8000, dtype=torch.uint16, device=x.device),
            bits,
        )
        f32 = encoded.view(torch.bfloat16).float()
        acc = f32 if acc is None else (acc + f32)
    return acc.to(torch.bfloat16)


class _SingleGpuLamportRing:
    """Four-rank Lamport buffer harness residing on one GPU for concurrent 4-stream runs."""

    def __init__(
        self,
        *,
        world_size: int,
        capacity_packs: int,
        region_packs: int,
        device: torch.device,
    ) -> None:
        self.world_size = int(world_size)
        self.capacity_packs = int(capacity_packs)
        self.region_packs = int(region_packs)
        self.device = device
        slot_packs = self.region_packs + self.world_size * self.capacity_packs
        self.slots = [
            [
                torch.zeros(slot_packs * 4, dtype=torch.int32, device=device)
                for _ in range(self.world_size)
            ]
            for _ in range(2)
        ]
        peer_ptrs = [0] * (2 * _oneshot_cute._MAX_RANKS)
        for s in range(2):
            for r in range(self.world_size):
                peer_ptrs[s * _oneshot_cute._MAX_RANKS + r] = self.slots[s][
                    r
                ].data_ptr()
        self.peer_table = torch.tensor(peer_ptrs, dtype=torch.int64, device=device)

        signal_bytes = pcie_oneshot._CuTeOneshotBackend.meta_size()
        self.signals = [
            torch.zeros(signal_bytes, dtype=torch.uint8, device=device)
            for _ in range(self.world_size)
        ]
        sig_ptrs = [0] * _oneshot_cute._MAX_RANKS
        for r in range(self.world_size):
            sig_ptrs[r] = self.signals[r].data_ptr()
        self.signal_table = torch.tensor(sig_ptrs, dtype=torch.int64, device=device)

    @property
    def peer_table_address(self) -> int:
        return int(self.peer_table.data_ptr())

    @property
    def signal_table_address(self) -> int:
        return int(self.signal_table.data_ptr())

    def reset(self) -> None:
        for slot_bufs in self.slots:
            for buf in slot_bufs:
                buf.zero_()
        for sig in self.signals:
            sig.zero_()

    def fill_nonzero_sentinels(self) -> None:
        """Pre-fill slots with -0.0 BF16 sentinels (0x80008000) for single-rank module warmup."""
        sentinel_i32 = int(
            torch.tensor(0x80008000, dtype=torch.uint32).view(torch.int32).item()
        )
        for slot_bufs in self.slots:
            for buf in slot_bufs:
                buf.fill_(sentinel_i32)

    def assert_all_slots_zero(self) -> None:
        for s_idx, slot_bufs in enumerate(self.slots):
            for r_idx, buf in enumerate(slot_bufs):
                nonzero = int(torch.count_nonzero(buf).item())
                assert nonzero == 0, (
                    f"Lamport slot {s_idx} rank {r_idx} has {nonzero} non-zero int32 words"
                )


def _run_four_streams(
    streams: list[torch.cuda.Stream],
    fn_for_rank,
    *,
    main_stream: torch.cuda.Stream | None = None,
) -> None:
    parent = torch.cuda.current_stream() if main_stream is None else main_stream
    start = torch.cuda.Event()
    start.record(parent)
    done_events = []
    for r, stream in enumerate(streams):
        stream.wait_event(start)
        with torch.cuda.stream(stream):
            fn_for_rank(r, stream)
        ev = torch.cuda.Event()
        ev.record(stream)
        done_events.append(ev)
    for ev in done_events:
        parent.wait_event(ev)


@pytest.mark.skipif(
    not _has_sm12x_cuda(),
    reason="requires SM120/SM121 CUDA GPU for live 4-stream Lamport execution",
)
@pytest.mark.parametrize("skip_rank", [0, 2])
@pytest.mark.parametrize("inplace", [False, True])
def test_cuda_oneshot_rsag_skip_rank_parity_and_graph(
    skip_rank: int,
    inplace: bool,
) -> None:
    from b12x._lib.compile_plan import load_programs
    from b12x._lib.utils.device import get_visible_sm_count

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    visible_sms = int(get_visible_sm_count(device))
    world_size = 4
    # Keep 4 * blocks strictly co-resident on both SM120 (188 SMs) and SM121 (48 SMs).
    blocks = 16 if visible_sms >= 64 else 8
    threads = 256

    # Include packs=5000 (> 16 * 256 = 4096) to exercise multi-iteration grid-stride
    # publish, reduce, and gather loops on SM120.
    pack_counts = (13, 17, 257, 2561, 5000)
    max_packs = max(pack_counts)
    ring_sym = _SingleGpuLamportRing(
        world_size=world_size, capacity_packs=max_packs, region_packs=32, device=device
    )
    ring_asym = _SingleGpuLamportRing(
        world_size=world_size, capacity_packs=max_packs, region_packs=32, device=device
    )

    sym_launchers = [
        _oneshot_cute.get_oneshot_launcher(
            "bfloat16",
            world_size,
            r,
            True,
            True,
            0,
            "remote_push_rsag",
            threads,
            ordinal,
            skip_rank=-1,
        )
        for r in range(world_size)
    ]
    asym_launchers = [
        _oneshot_cute.get_oneshot_launcher(
            "bfloat16",
            world_size,
            r,
            True,
            True,
            0,
            "remote_push_rsag",
            threads,
            ordinal,
            skip_rank=skip_rank,
        )
        for r in range(world_size)
    ]
    for fn in (*sym_launchers, *asym_launchers):
        load_programs(fn)

    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]
    # Pre-load every rank's CUDA module sequentially before concurrent 4-stream
    # launches so first-launch cuModuleLoadData cannot serialize behind an
    # active Lamport spin-wait on another stream.
    warmup_buf = torch.zeros((8,), dtype=torch.bfloat16, device=device)
    for launchers, ring in ((sym_launchers, ring_sym), (asym_launchers, ring_asym)):
        for r in range(world_size):
            launchers[r](
                ring.peer_table_address,
                ring.signal_table_address,
                warmup_buf.data_ptr(),
                warmup_buf.data_ptr(),
                0,
                ring.region_packs,
                ring.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
            )
        torch.cuda.synchronize(device)
        ring.reset()

    torch.manual_seed(120 + skip_rank * 7 + int(inplace))

    for packs in pack_counts:
        elems = packs * 8
        xs_src = [
            torch.randn((elems,), dtype=torch.bfloat16, device=device)
            for _ in range(world_size)
        ]
        # Inject adversarial +0.0 / -0.0 lanes to verify Lamport sentinel fidelity.
        xs_src[0][0] = 0.0
        xs_src[1][0] = -0.0
        xs_src[2][1] = 0.0
        expected = _canonical_bf16_sum(xs_src)

        xs_sym = [x.clone() for x in xs_src]
        outs_sym = xs_sym if inplace else [torch.empty_like(x) for x in xs_sym]
        xs_asym = [x.clone() for x in xs_src]
        outs_asym = xs_asym if inplace else [torch.empty_like(x) for x in xs_asym]

        _run_four_streams(
            streams,
            lambda r, _s, packs=packs: sym_launchers[r](
                ring_sym.peer_table_address,
                ring_sym.signal_table_address,
                xs_sym[r].data_ptr(),
                outs_sym[r].data_ptr(),
                packs,
                ring_sym.region_packs,
                ring_sym.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
            ),
        )
        _run_four_streams(
            streams,
            lambda r, _s, packs=packs: asym_launchers[r](
                ring_asym.peer_table_address,
                ring_asym.signal_table_address,
                xs_asym[r].data_ptr(),
                outs_asym[r].data_ptr(),
                packs,
                ring_asym.region_packs,
                ring_asym.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
            ),
        )
        torch.cuda.synchronize(device)
        for r in range(world_size):
            torch.testing.assert_close(outs_asym[r], outs_sym[r], rtol=0, atol=0)
            torch.testing.assert_close(outs_asym[r], expected, rtol=0, atol=0)
        ring_asym.assert_all_slots_zero()

    # 4-stream CUDA-graph capture and multi-replay with mutated inputs.
    graph_packs = 2561
    graph_elems = graph_packs * 8
    ring_asym.reset()
    g_inputs = [
        torch.randn((graph_elems,), dtype=torch.bfloat16, device=device)
        for _ in range(world_size)
    ]
    g_outputs = g_inputs if inplace else [torch.empty_like(x) for x in g_inputs]
    capture_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        _run_four_streams(
            streams,
            lambda r, _s: asym_launchers[r](
                ring_asym.peer_table_address,
                ring_asym.signal_table_address,
                g_inputs[r].data_ptr(),
                g_outputs[r].data_ptr(),
                graph_packs,
                ring_asym.region_packs,
                ring_asym.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
            ),
            main_stream=capture_stream,
        )
    torch.cuda.synchronize(device)

    for step in range(6):
        fresh = [
            torch.randn((graph_elems,), dtype=torch.bfloat16, device=device)
            * (step + 1)
            for _ in range(world_size)
        ]
        fresh[step % world_size][0] = 0.0
        expected = _canonical_bf16_sum(fresh)
        for r in range(world_size):
            g_inputs[r].copy_(fresh[r])
            if not inplace:
                g_outputs[r].fill_(float("nan"))
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_stats(device)
        graph.replay()
        torch.cuda.synchronize(device)
        after = torch.cuda.memory_stats(device)
        assert before["allocation.all.allocated"] == after["allocation.all.allocated"]
        for r in range(world_size):
            torch.testing.assert_close(g_outputs[r], expected, rtol=0, atol=0)
        ring_asym.assert_all_slots_zero()
    graph.reset()


@pytest.mark.skipif(
    not _has_sm12x_cuda(),
    reason="requires SM120/SM121 CUDA GPU for live 4-stream trimmed RSAG execution",
)
def test_cuda_trimmed_oneshot_rsag_skip_rank_parity_and_graph() -> None:
    from b12x._lib.compile_plan import load_programs
    from b12x._lib.utils.device import get_visible_sm_count

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    visible_sms = int(get_visible_sm_count(device))
    world_size = 4
    skip_rank = 2
    blocks = 16 if visible_sms >= 64 else 8
    threads = 256
    max_rows = 8
    hidden = 4096
    row_packs = hidden // 8
    total_packs = max_rows * row_packs

    ring_sym = _SingleGpuLamportRing(
        world_size=world_size,
        capacity_packs=total_packs,
        region_packs=32,
        device=device,
    )
    ring_asym = _SingleGpuLamportRing(
        world_size=world_size,
        capacity_packs=total_packs,
        region_packs=32,
        device=device,
    )

    sym_launchers = [
        _oneshot_cute.get_oneshot_launcher(
            "bfloat16",
            world_size,
            r,
            True,
            True,
            0,
            "remote_push_rsag",
            threads,
            ordinal,
            has_live_rows=True,
            skip_rank=-1,
        )
        for r in range(world_size)
    ]
    asym_launchers = [
        _oneshot_cute.get_oneshot_launcher(
            "bfloat16",
            world_size,
            r,
            True,
            True,
            0,
            "remote_push_rsag",
            threads,
            ordinal,
            has_live_rows=True,
            skip_rank=skip_rank,
        )
        for r in range(world_size)
    ]
    for fn in (*sym_launchers, *asym_launchers):
        load_programs(fn)

    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]
    live_rows_buf = torch.zeros((1,), dtype=torch.int32, device=device)
    xs_sym = [
        torch.randn((max_rows, hidden), dtype=torch.bfloat16, device=device)
        for _ in range(world_size)
    ]
    xs_asym = [x.clone() for x in xs_sym]
    outs_sym = [torch.full_like(x, -7.0) for x in xs_sym]
    outs_asym = [torch.full_like(x, -7.0) for x in xs_asym]

    # Sequential module warmup with live_rows=0 (zero payload loops, no peer spin).
    live_rows_buf.fill_(0)
    for launchers, ring in ((sym_launchers, ring_sym), (asym_launchers, ring_asym)):
        for r in range(world_size):
            launchers[r](
                ring.peer_table_address,
                ring.signal_table_address,
                xs_asym[r].data_ptr(),
                outs_asym[r].data_ptr(),
                total_packs,
                ring.region_packs,
                ring.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
                live_rows_address=live_rows_buf.data_ptr(),
                row_packs=row_packs,
            )
        torch.cuda.synchronize(device)
        ring.reset()

    for live_rows in (0, 1, 3, 5, 8):
        live_rows_buf.fill_(live_rows)
        for r in range(world_size):
            outs_sym[r].fill_(-7.0)
            outs_asym[r].fill_(-7.0)
        _run_four_streams(
            streams,
            lambda r, _s: sym_launchers[r](
                ring_sym.peer_table_address,
                ring_sym.signal_table_address,
                xs_sym[r].data_ptr(),
                outs_sym[r].data_ptr(),
                total_packs,
                ring_sym.region_packs,
                ring_sym.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
                live_rows_address=live_rows_buf.data_ptr(),
                row_packs=row_packs,
            ),
        )
        _run_four_streams(
            streams,
            lambda r, _s: asym_launchers[r](
                ring_asym.peer_table_address,
                ring_asym.signal_table_address,
                xs_asym[r].data_ptr(),
                outs_asym[r].data_ptr(),
                total_packs,
                ring_asym.region_packs,
                ring_asym.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
                live_rows_address=live_rows_buf.data_ptr(),
                row_packs=row_packs,
            ),
        )
        torch.cuda.synchronize(device)
        expected = _canonical_bf16_sum(xs_asym)
        for r in range(world_size):
            torch.testing.assert_close(outs_asym[r], outs_sym[r], rtol=0, atol=0)
            if live_rows > 0:
                torch.testing.assert_close(
                    outs_asym[r][:live_rows], expected[:live_rows], rtol=0, atol=0
                )
            if live_rows < max_rows:
                assert torch.all(outs_asym[r][live_rows:] == -7.0)
        ring_asym.assert_all_slots_zero()

    # In-place aliasing check on partial live_rows=3.
    live_rows_buf.fill_(3)
    ip_src = [
        torch.randn((max_rows, hidden), dtype=torch.bfloat16, device=device)
        for _ in range(world_size)
    ]
    ip_expected = _canonical_bf16_sum(ip_src)
    ip_tail = [t[3:].clone() for t in ip_src]
    ip_bufs = [t.clone() for t in ip_src]
    _run_four_streams(
        streams,
        lambda r, _s: asym_launchers[r](
            ring_asym.peer_table_address,
            ring_asym.signal_table_address,
            ip_bufs[r].data_ptr(),
            ip_bufs[r].data_ptr(),
            total_packs,
            ring_asym.region_packs,
            ring_asym.capacity_packs,
            0,
            0,
            0,
            0,
            blocks,
            live_rows_address=live_rows_buf.data_ptr(),
            row_packs=row_packs,
        ),
    )
    torch.cuda.synchronize(device)
    for r in range(world_size):
        torch.testing.assert_close(ip_bufs[r][:3], ip_expected[:3], rtol=0, atol=0)
        torch.testing.assert_close(ip_bufs[r][3:], ip_tail[r], rtol=0, atol=0)
    ring_asym.assert_all_slots_zero()

    # CUDA-graph replay with dynamically updated live_rows across replays.
    ring_asym.reset()
    capture_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        _run_four_streams(
            streams,
            lambda r, _s: asym_launchers[r](
                ring_asym.peer_table_address,
                ring_asym.signal_table_address,
                xs_asym[r].data_ptr(),
                outs_asym[r].data_ptr(),
                total_packs,
                ring_asym.region_packs,
                ring_asym.capacity_packs,
                0,
                0,
                0,
                0,
                blocks,
                live_rows_address=live_rows_buf.data_ptr(),
                row_packs=row_packs,
            ),
            main_stream=capture_stream,
        )
    torch.cuda.synchronize(device)

    for live_rows in (2, 7, 1, 8):
        fresh = [
            torch.randn((max_rows, hidden), dtype=torch.bfloat16, device=device)
            for _ in range(world_size)
        ]
        expected = _canonical_bf16_sum(fresh)
        live_rows_buf.fill_(live_rows)
        for r in range(world_size):
            xs_asym[r].copy_(fresh[r])
            outs_asym[r].fill_(-3.0)
        torch.cuda.synchronize(device)
        graph.replay()
        torch.cuda.synchronize(device)
        for r in range(world_size):
            torch.testing.assert_close(
                outs_asym[r][:live_rows], expected[:live_rows], rtol=0, atol=0
            )
            if live_rows < max_rows:
                assert torch.all(outs_asym[r][live_rows:] == -3.0)
        ring_asym.assert_all_slots_zero()
    graph.reset()


@pytest.mark.skipif(
    not _has_sm12x_cuda(),
    reason="requires SM120/SM121 CUDA GPU for live 4-stream ClusterMhcAllReducePostYNorm",
)
def test_cuda_cluster_mhc_rsag_skip_rank_parity_and_graph() -> None:
    from b12x._lib.compile_plan import load_programs
    from b12x._lib.utils.device import get_visible_sm_count

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    visible_sms = int(get_visible_sm_count(device))
    world_size = 4
    skip_rank = 2
    hidden = 4096
    # M=2 with cluster_size=4 launches 8 CTAs/rank (32 total, fits 48-SM SM121);
    # M=8 with cluster_size=1 launches 8 CTAs/rank (32 total) on the cs=1 path.
    token_cases = (2, 4, 8) if visible_sms >= 64 else (2, 8)
    max_tokens = max(token_cases)
    shard_packs = max_tokens * (hidden // 8) + 64
    region_packs = 128

    ring_sym = _SingleGpuLamportRing(
        world_size=world_size,
        capacity_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )
    ring_asym = _SingleGpuLamportRing(
        world_size=world_size,
        capacity_packs=shard_packs,
        region_packs=region_packs,
        device=device,
    )

    sym_runners = [
        compile_cluster_allreduce_post_y_norm(
            ordinal,
            hidden,
            world_size,
            r,
            1e-6,
            torch.bfloat16,
            emit_mxfp8=False,
            has_addend=True,
            device_slot_selection=True,
            slot_bias=0,
            transport="rsag",
            skip_rank=-1,
        )
        for r in range(world_size)
    ]
    asym_runners = [
        compile_cluster_allreduce_post_y_norm(
            ordinal,
            hidden,
            world_size,
            r,
            1e-6,
            torch.bfloat16,
            emit_mxfp8=False,
            has_addend=True,
            device_slot_selection=True,
            slot_bias=0,
            transport="rsag",
            skip_rank=skip_rank,
        )
        for r in range(world_size)
    ]
    for runner in (*sym_runners, *asym_runners):
        load_programs(runner)

    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]
    torch.manual_seed(2026)

    # Pre-load every rank's cs=4 (M=2) and cs=1 (M=8) CUDA modules sequentially
    # using pre-filled non-zero Lamport sentinels so cuModuleLoadData never
    # serializes behind a concurrent stream's spin-wait.
    for warm_tokens in (2, 8):
        w_x = torch.zeros((warm_tokens, hidden), dtype=torch.bfloat16, device=device)
        w_add = torch.zeros((warm_tokens, hidden), dtype=torch.bfloat16, device=device)
        w_res = torch.zeros(
            (warm_tokens, 4, hidden), dtype=torch.bfloat16, device=device
        )
        w_pp = torch.ones((warm_tokens, 4), dtype=torch.float32, device=device)
        w_pc = torch.ones((warm_tokens, 4, 4), dtype=torch.float32, device=device)
        w_inc = torch.ones((warm_tokens, 4), dtype=torch.float32, device=device)
        w_nw = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
        w_out = torch.empty_like(w_res)
        w_y = torch.empty_like(w_x)
        for runners, ring in ((sym_runners, ring_sym), (asym_runners, ring_asym)):
            for r in range(world_size):
                ring.fill_nonzero_sentinels()
                runners[r](
                    ring.peer_table_address,
                    ring.signal_table_address,
                    w_x,
                    w_res,
                    w_pp,
                    w_pc,
                    w_inc,
                    w_nw,
                    w_out,
                    w_y,
                    shard_packs=shard_packs,
                    payload_ready_region_packs=region_packs,
                    input_addend=w_add,
                )
                torch.cuda.synchronize(device)
            ring.reset()

    for tokens in token_cases:
        xs = [
            (
                torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
            ).contiguous()
            for _ in range(world_size)
        ]
        addends = [
            (
                torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.25
            ).contiguous()
            for _ in range(world_size)
        ]
        residual = (
            torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        prev_post = torch.rand(
            tokens, 4, dtype=torch.float32, device=device
        ).contiguous()
        prev_comb = torch.softmax(
            torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
        ).contiguous()
        incoming = torch.softmax(
            torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
        ).contiguous()
        norm_weight = (
            torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
        ).contiguous()

        outs_sym = [torch.empty_like(residual) for _ in range(world_size)]
        ys_sym = [torch.empty_like(xs[0]) for _ in range(world_size)]
        outs_asym = [torch.empty_like(residual) for _ in range(world_size)]
        ys_asym = [torch.empty_like(xs[0]) for _ in range(world_size)]

        _run_four_streams(
            streams,
            lambda r, stream: sym_runners[r](
                ring_sym.peer_table_address,
                ring_sym.signal_table_address,
                xs[r],
                residual,
                prev_post,
                prev_comb,
                incoming,
                norm_weight,
                outs_sym[r],
                ys_sym[r],
                shard_packs=shard_packs,
                payload_ready_region_packs=region_packs,
                input_addend=addends[r],
                stream=stream,
            ),
        )
        _run_four_streams(
            streams,
            lambda r, stream: asym_runners[r](
                ring_asym.peer_table_address,
                ring_asym.signal_table_address,
                xs[r],
                residual,
                prev_post,
                prev_comb,
                incoming,
                norm_weight,
                outs_asym[r],
                ys_asym[r],
                shard_packs=shard_packs,
                payload_ready_region_packs=region_packs,
                input_addend=addends[r],
                stream=stream,
            ),
        )
        torch.cuda.synchronize(device)
        for r in range(world_size):
            torch.testing.assert_close(outs_asym[r], outs_sym[r], rtol=0, atol=0)
            torch.testing.assert_close(ys_asym[r], ys_sym[r], rtol=0, atol=0)
        ring_asym.assert_all_slots_zero()

    # 4-stream CUDA-graph capture and replay on M=2 (cluster_size=4, rsag, skip_rank=2).
    g_tokens = 2
    ring_sym.reset()
    ring_asym.reset()
    g_xs = [
        (
            torch.randn(g_tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
        ).contiguous()
        for _ in range(world_size)
    ]
    g_addends = [
        (
            torch.randn(g_tokens, hidden, dtype=torch.bfloat16, device=device) * 0.25
        ).contiguous()
        for _ in range(world_size)
    ]
    g_residual = (
        torch.randn(g_tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    g_prev_post = torch.rand(
        g_tokens, 4, dtype=torch.float32, device=device
    ).contiguous()
    g_prev_comb = torch.softmax(
        torch.randn(g_tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    g_incoming = torch.softmax(
        torch.randn(g_tokens, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    g_norm_weight = (
        torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    ).contiguous()
    g_outs_asym = [torch.empty_like(g_residual) for _ in range(world_size)]
    g_ys_asym = [torch.empty_like(g_xs[0]) for _ in range(world_size)]
    ref_outs_sym = [torch.empty_like(g_residual) for _ in range(world_size)]
    ref_ys_sym = [torch.empty_like(g_xs[0]) for _ in range(world_size)]

    capture_stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        _run_four_streams(
            streams,
            lambda r, stream: asym_runners[r](
                ring_asym.peer_table_address,
                ring_asym.signal_table_address,
                g_xs[r],
                g_residual,
                g_prev_post,
                g_prev_comb,
                g_incoming,
                g_norm_weight,
                g_outs_asym[r],
                g_ys_asym[r],
                shard_packs=shard_packs,
                payload_ready_region_packs=region_packs,
                input_addend=g_addends[r],
                stream=stream,
            ),
            main_stream=capture_stream,
        )
    torch.cuda.synchronize(device)

    for step in range(4):
        for r in range(world_size):
            g_xs[r].copy_(
                torch.randn(g_tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
            )
            g_addends[r].copy_(
                torch.randn(g_tokens, hidden, dtype=torch.bfloat16, device=device)
                * 0.25
            )
            g_outs_asym[r].fill_(float("nan"))
            g_ys_asym[r].fill_(float("nan"))
        torch.cuda.synchronize(device)
        graph.replay()
        _run_four_streams(
            streams,
            lambda r, stream: sym_runners[r](
                ring_sym.peer_table_address,
                ring_sym.signal_table_address,
                g_xs[r],
                g_residual,
                g_prev_post,
                g_prev_comb,
                g_incoming,
                g_norm_weight,
                ref_outs_sym[r],
                ref_ys_sym[r],
                shard_packs=shard_packs,
                payload_ready_region_packs=region_packs,
                input_addend=g_addends[r],
                stream=stream,
            ),
        )
        torch.cuda.synchronize(device)
        for r in range(world_size):
            torch.testing.assert_close(g_outs_asym[r], ref_outs_sym[r], rtol=0, atol=0)
            torch.testing.assert_close(g_ys_asym[r], ref_ys_sym[r], rtol=0, atol=0)
        ring_asym.assert_all_slots_zero()
    graph.reset()
