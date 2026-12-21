"""SM12x NVFP4 scheduling decisions need only shape and L2 capacity."""

import pytest

from flashinfer.gemm.gemm_base import _sm12x_nvfp4_group_m


@pytest.mark.parametrize("tile_m", [64, 128])
def test_nvfp4_panel_size(tile_m):
    mib = 1024**2

    def rows(m, n, k, l2_mib):
        group = _sm12x_nvfp4_group_m(m, n, k, tile_m, l2_mib * mib)
        return tile_m * group if group > 1 else 0

    # A and its scales occupy 54 MiB. Keep the default on larger caches.
    assert rows(8192, 4096, 12288, 24) == 2048
    assert rows(8192, 4096, 12288, 48) == 4096
    assert rows(8192, 4096, 12288, 128) == 0
    assert rows(12288, 4096, 16384, 128) == 0
    assert rows(16384, 4096, 12288, 128) == 0
    assert rows(24576, 4096, 12288, 128) == 4096
    assert rows(8192, 4096, 16384, 24) == 1024

    # Just above the GB10 panel limits, use the next smaller group.
    assert rows(6144, 4096, 7200, 24) == 2048
    assert rows(8192, 4096, 14400, 24) == 1024

    # A 4096-wide operand reaches 3/4 of 24 MiB at 8192 rows.
    assert rows(8192, 4096, 4096, 24) == 4096
    assert rows(4096, 4096, 4096, 24) == 0
    assert rows(8192, 4096, 12288, 0) == 0
    assert rows(8192, 2048, 12288, 24) == 0
    assert rows(8191, 4096, 12288, 24) == 0
