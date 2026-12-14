# SPDX-License-Identifier: Apache-2.0
"""Asymmetric PCIe narrow-rank detection and rank-uniform ``skip_rank`` resolution.

When a tensor-parallel group of PCIe GPUs contains a single rank whose current
PCIe link width is at most half the minimum link width of every other rank (for
example one Gen5 x8 link alongside Gen5 x16 peers), omitting that rank from
reducer ownership in 2-hop reduce-scatter + all-gather cuts its wire traffic
from 1.5P TX / 1.5P RX to 1.0P TX / 1.0P RX.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Sequence

import torch
from torch.distributed import ProcessGroup


_PROC_NVIDIA_GPUS = Path("/proc/driver/nvidia/gpus")
_SYS_PCI_DEVICES = Path("/sys/bus/pci/devices")


def _normalize_bdf_for_sysfs(bus_id: str) -> str | None:
    """Normalize a PCI domain:bus:device.function string to Linux sysfs format."""
    parts = bus_id.strip().lower().split(":")
    if len(parts) != 3:
        return None
    try:
        domain = int(parts[0], 16)
        bus = int(parts[1], 16)
        dev_func = parts[2]
        dev_str, func_str = dev_func.split(".")
        dev = int(dev_str, 16)
        func = int(func_str, 16)
    except ValueError:
        return None
    domain_str = f"{domain:04x}" if domain <= 0xFFFF else f"{domain:x}"
    return f"{domain_str}:{bus:02x}:{dev:02x}.{func:x}"


def _bdf_sort_key(bdf: str) -> tuple[int, int, int, int]:
    parts = bdf.split(":")
    dev_str, func_str = parts[2].split(".")
    return (
        int(parts[0], 16),
        int(parts[1], 16),
        int(dev_str, 16),
        int(func_str, 16),
    )


def _read_sysfs_link_width(bdf: str) -> int:
    """Read ``/sys/bus/pci/devices/<bdf>/current_link_width``, or 0 if unavailable."""
    normalized = _normalize_bdf_for_sysfs(bdf)
    if normalized is None:
        return 0
    path = _SYS_PCI_DEVICES / normalized / "current_link_width"
    try:
        raw = path.read_text(encoding="ascii").strip()
        width = int(raw)
    except (OSError, ValueError):
        return 0
    return width if width > 0 else 0


def _proc_nvidia_physical_gpus() -> list[tuple[str, str]] | None:
    """Return ``[(sysfs_bdf, uuid), ...]`` sorted by PCI BDF, or ``None`` if unavailable."""
    if not _PROC_NVIDIA_GPUS.is_dir():
        return None
    entries: list[tuple[str, str]] = []
    try:
        children = list(_PROC_NVIDIA_GPUS.iterdir())
    except OSError:
        return None
    for child in children:
        bdf = _normalize_bdf_for_sysfs(child.name)
        if bdf is None:
            continue
        uuid = ""
        info_path = child / "information"
        try:
            for line in info_path.read_text(
                encoding="ascii", errors="replace"
            ).splitlines():
                if line.startswith("GPU UUID:"):
                    uuid = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        entries.append((bdf, uuid))
    entries.sort(key=lambda item: _bdf_sort_key(item[0]))
    return entries


def _proc_nvidia_visible_bdfs() -> list[str] | None:
    """Resolve visible GPU sysfs BDFs from procfs without CUDA init when unambiguous.

    Returns ``None`` whenever ordinal ordering cannot be guaranteed from procfs
    alone (for example multi-GPU numeric indexing without
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, MIG tokens, abbreviated UUIDs, or
    numeric ``NVIDIA_VISIBLE_DEVICES`` subsets) so callers fall back to
    ``libcuda`` driver metadata queries.
    """
    physical = _proc_nvidia_physical_gpus()
    if physical is None:
        return None

    pci_bus_order = os.environ.get("CUDA_DEVICE_ORDER", "").strip() == "PCI_BUS_ID"
    nvidia_visible = os.environ.get("NVIDIA_VISIBLE_DEVICES")
    if nvidia_visible is not None:
        nv_stripped = nvidia_visible.strip()
        nv_lower = nv_stripped.lower()
        if nv_lower in ("", "none", "void"):
            return []
        if nv_lower != "all":
            filtered: list[tuple[str, str]] = []
            seen_nv: set[str] = set()
            for raw_token in nv_stripped.split(","):
                token = raw_token.strip()
                if not token:
                    continue
                if not token.startswith("GPU-"):
                    # Numeric container indices or MIG tokens cannot be mapped
                    # safely against host procfs; defer to libcuda.
                    return None
                matched_entry: tuple[str, str] | None = None
                for entry in physical:
                    if entry[1] and entry[1] == token:
                        matched_entry = entry
                        break
                if matched_entry is None:
                    return None
                if matched_entry[0] not in seen_nv:
                    seen_nv.add(matched_entry[0])
                    filtered.append(matched_entry)
            if pci_bus_order:
                filtered.sort(key=lambda item: _bdf_sort_key(item[0]))
            physical = filtered

    visible_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_env is None:
        if len(physical) > 1 and not pci_bus_order:
            return None
        return [bdf for bdf, _ in physical]
    stripped = visible_env.strip()
    if not stripped:
        return []
    visible: list[str] = []
    seen: set[str] = set()
    for raw_token in stripped.split(","):
        token = raw_token.strip()
        if not token:
            break
        matched_bdf: str | None = None
        if token.startswith("MIG-"):
            return None
        if token.startswith("GPU-"):
            for bdf, uuid in physical:
                if uuid and uuid == token:
                    matched_bdf = bdf
                    break
            if matched_bdf is None:
                # Unmatched or abbreviated GPU UUID; defer to libcuda rather
                # than loosely prefix-matching procfs entries.
                return None
        else:
            if len(physical) > 1 and not pci_bus_order:
                return None
            try:
                idx = int(token)
            except ValueError:
                break
            if idx < 0 or idx >= len(physical):
                break
            matched_bdf = physical[idx][0]
        if matched_bdf not in seen:
            seen.add(matched_bdf)
            visible.append(matched_bdf)
    return visible


def _libcuda_query_bdf(ordinal: int) -> str | None:
    """Query a visible CUDA ordinal's PCI BDF via driver metadata calls (no CUDA context)."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    try:
        if libcuda.cuInit(0) != 0:
            return None
        count = ctypes.c_int(0)
        if libcuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or ordinal >= count.value:
            return None
        device = ctypes.c_int(0)
        if libcuda.cuDeviceGet(ctypes.byref(device), ctypes.c_int(ordinal)) != 0:
            return None
        buf = ctypes.create_string_buffer(32)
        if libcuda.cuDeviceGetPCIBusId(buf, ctypes.c_int(32), device) != 0:
            return None
        return _normalize_bdf_for_sysfs(buf.value.decode("ascii", errors="ignore"))
    except (AttributeError, OSError):
        return None


def _libcuda_device_count() -> int:
    """Return visible CUDA device count via driver metadata calls (no CUDA context)."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 0
    try:
        if libcuda.cuInit(0) != 0:
            return 0
        count = ctypes.c_int(0)
        if libcuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return 0
        return max(0, int(count.value))
    except (AttributeError, OSError):
        return 0


def query_local_pcie_link_width(device_index: int | torch.device | str) -> int:
    """Return current PCIe lane width (e.g. ``16`` or ``8``) for ``device_index``, or ``0``.

    Reads ``/sys/bus/pci/devices/<bdf>/current_link_width``. When CUDA is already
    initialized in the current process, uses ``torch.cuda.get_device_properties``
    for exact parity with PyTorch ordinals (falling back to context-free
    ``libcuda.so.1`` ``cuDeviceGetPCIBusId``); otherwise resolves unambiguous
    PCI BDFs from ``/proc/driver/nvidia/gpus`` and falls back to
    ``libcuda.so.1`` driver metadata queries without creating a CUDA context.
    A bare ``"cuda"`` string or ``torch.device("cuda")`` without an explicit
    index resolves to ``torch.cuda.current_device()`` when CUDA is already
    initialized, and defaults to ordinal ``0`` otherwise to avoid triggering
    implicit CUDA initialization.
    """
    if isinstance(device_index, str):
        device_index = torch.device(device_index)
    if isinstance(device_index, torch.device):
        if device_index.type != "cuda":
            return 0
        if device_index.index is None:
            ordinal = (
                int(torch.cuda.current_device()) if torch.cuda.is_initialized() else 0
            )
        else:
            ordinal = int(device_index.index)
    else:
        ordinal = int(device_index)
    if ordinal < 0:
        return 0

    if torch.cuda.is_initialized():
        try:
            props = torch.cuda.get_device_properties(ordinal)
            bdf = (
                f"{int(props.pci_domain_id):04x}:"
                f"{int(props.pci_bus_id):02x}:"
                f"{int(props.pci_device_id):02x}.0"
            )
            width = _read_sysfs_link_width(bdf)
            if width > 0:
                return width
        except Exception:
            pass
        bdf = _libcuda_query_bdf(ordinal)
        return _read_sysfs_link_width(bdf) if bdf is not None else 0

    visible_bdfs = _proc_nvidia_visible_bdfs()
    if visible_bdfs is not None:
        if ordinal >= len(visible_bdfs):
            return 0
        return _read_sysfs_link_width(visible_bdfs[ordinal])

    bdf = _libcuda_query_bdf(ordinal)
    return _read_sysfs_link_width(bdf) if bdf is not None else 0


def validate_skip_rank(
    skip_rank: int,
    world_size: int,
    *,
    min_world_size: int = 4,
    label: str = "skip_rank",
) -> int:
    """Validate an explicit ``skip_rank`` (``-1`` or ``0 <= skip_rank < world_size``)."""
    if isinstance(skip_rank, bool) or not isinstance(skip_rank, int):
        raise TypeError(f"{label} must be an int, got {type(skip_rank).__name__}")
    sr = int(skip_rank)
    if sr == -1:
        return -1
    ws = int(world_size)
    min_ws = max(3, int(min_world_size))
    if ws < min_ws or not 0 <= sr < ws:
        raise ValueError(
            f"invalid {label} {sr} for world_size {ws}; "
            f"requires -1 or 0 <= skip_rank < world_size with world_size >= {min_ws}"
        )
    return sr


def pull_shard_divisor(
    world_size: int,
    skip_rank: int,
    *,
    transport: str = "pull",
) -> int:
    """Return active reducer count for two-shot pull shard sizing."""
    ws = int(world_size)
    sr = int(skip_rank)
    return ws - 1 if transport == "pull" and 0 <= sr < ws else ws


def _parse_skip_rank_env(
    world_size: int,
    *,
    min_world_size: int = 4,
) -> int | None:
    """Parse ``B12X_PCIE_SKIP_RANK`` -> ``None`` (auto), ``-1`` (off), or rank index."""
    raw = os.getenv("B12X_PCIE_SKIP_RANK", "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("-1", "none", "off", "false", "disabled"):
        return -1
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"unrecognized B12X_PCIE_SKIP_RANK value {raw!r}; expected 'auto', '-1', or a rank index"
        ) from exc
    return validate_skip_rank(
        parsed,
        world_size,
        min_world_size=min_world_size,
        label="PCIe skip_rank",
    )


def _visible_device_count_no_init() -> int:
    if torch.cuda.is_initialized():
        return int(torch.cuda.device_count())
    visible_bdfs = _proc_nvidia_visible_bdfs()
    if visible_bdfs is not None:
        return len(visible_bdfs)
    return _libcuda_device_count()


def resolve_pcie_skip_rank(
    world_size: int,
    link_widths: Sequence[int] | None = None,
    skip_rank: int | None = None,
    *,
    min_world_size: int = 4,
) -> int:
    """Resolve the narrow PCIe rank excluded from 2-hop RSAG reducer ownership.

    Returns ``-1`` when disabled, when ``world_size < min_world_size``, or when
    no unique rank has ``width > 0`` and ``width <= min(other_widths) // 2``.
    Controlled by ``B12X_PCIE_SKIP_RANK=auto|-1|<rank>`` (default ``"auto"``)
    unless an explicit ``skip_rank`` integer is provided.
    """
    world_size_i = int(world_size)
    min_ws = max(3, int(min_world_size))
    if skip_rank is not None:
        return validate_skip_rank(
            skip_rank,
            world_size_i,
            min_world_size=min_ws,
            label="PCIe skip_rank",
        )

    if world_size_i < min_ws:
        return -1

    env_override = _parse_skip_rank_env(world_size_i, min_world_size=min_ws)
    if env_override is not None:
        return env_override

    if link_widths is None:
        if _visible_device_count_no_init() != world_size_i:
            return -1
        widths = [query_local_pcie_link_width(r) for r in range(world_size_i)]
    else:
        widths = [int(w) for w in link_widths]
        if len(widths) != world_size_i:
            raise ValueError(
                f"link_widths length ({len(widths)}) must match world_size ({world_size_i})"
            )

    if any(w <= 0 for w in widths):
        return -1

    narrow = [
        r
        for r, w in enumerate(widths)
        if w <= min(widths[j] for j in range(world_size_i) if j != r) // 2
    ]
    return narrow[0] if len(narrow) == 1 else -1


def negotiate_pcie_skip_rank(
    *,
    device: torch.device | int | str,
    exchange_group: ProcessGroup | None,
    world_size: int,
    skip_rank: int | None = None,
    min_world_size: int = 4,
) -> int:
    """All-gather per-rank PCIe link widths and overrides across ``exchange_group``.

    All validation errors (invalid explicit ``skip_rank`` or invalid
    ``B12X_PCIE_SKIP_RANK``) are gathered across ``exchange_group`` before
    raising so a single misconfigured rank never hangs peers, and explicit
    overrides are checked for agreement across every rank.
    """
    world_size_i = int(world_size)
    min_ws = max(3, int(min_world_size))

    if exchange_group is None:
        return resolve_pcie_skip_rank(
            world_size_i, skip_rank=skip_rank, min_world_size=min_ws
        )

    local_error: str | None = None
    local_override: int | None = None
    if skip_rank is not None:
        try:
            local_override = validate_skip_rank(
                skip_rank,
                world_size_i,
                min_world_size=min_ws,
                label="PCIe skip_rank",
            )
        except (TypeError, ValueError) as exc:
            local_error = f"{type(exc).__name__}: {exc}"
    elif world_size_i < min_ws:
        local_override = -1
    else:
        try:
            local_override = _parse_skip_rank_env(world_size_i, min_world_size=min_ws)
        except ValueError as exc:
            local_error = f"{type(exc).__name__}: {exc}"

    local_width = (
        0
        if (local_error is not None or local_override is not None)
        else query_local_pcie_link_width(device)
    )

    from .pcie_oneshot import _broadcast_gather_object

    gathered = _broadcast_gather_object(
        (local_width, local_override, local_error), exchange_group
    )
    if len(gathered) != world_size_i:
        raise RuntimeError(
            f"PCIe skip_rank negotiation gathered {len(gathered)} entries for world_size={world_size_i}"
        )

    errors = [
        (rank_idx, item[2])
        for rank_idx, item in enumerate(gathered)
        if len(item) >= 3 and item[2] is not None
    ]
    if errors:
        detail = ", ".join(f"rank {r}: {msg}" for r, msg in errors)
        raise ValueError(f"invalid PCIe skip_rank configuration ({detail})")

    overrides = {item[1] for item in gathered}
    if len(overrides) != 1:
        raise RuntimeError(
            f"PCIe skip_rank override differs across ranks: {[item[1] for item in gathered]}"
        )
    agreed_override = next(iter(overrides))
    if agreed_override is not None:
        return int(agreed_override)
    widths = [int(item[0]) for item in gathered]
    return resolve_pcie_skip_rank(
        world_size_i, link_widths=widths, min_world_size=min_ws
    )


__all__ = [
    "negotiate_pcie_skip_rank",
    "pull_shard_divisor",
    "query_local_pcie_link_width",
    "resolve_pcie_skip_rank",
    "validate_skip_rank",
]
