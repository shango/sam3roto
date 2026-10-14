"""PERFORMANCE 9 and FR-PRF-04: the VRAM estimator and the shipped GPU profiles."""

import pytest

from sam3roto.perf.estimate import max_chunk_len, profile_for, profiles, roto_pass


def test_profiles_load() -> None:
    a4500 = profiles()["rtx_a4500"]
    assert a4500.gpu == "NVIDIA RTX A4500" and a4500.vram_gb == 20.0 and a4500.benchmarks


@pytest.mark.parametrize("name", sorted(profiles()))
def test_profile_never_underpredicts_its_benchmarks_by_more_than_10_percent(name: str) -> None:
    """PERFORMANCE 9: a test fails if a profile underpredicts a recorded benchmark by >10%."""
    p = profiles()[name]
    for b in p.benchmarks:
        e = roto_pass(p, b["objects"], b["frames"], b["pass"], b.get("detector_batch", 1))
        assert e.peak_gb >= 0.9 * b["peak_gb"], b
        assert e.peak_gb <= 1.1 * b["peak_gb"], b  # and stays useful: not wildly over


def test_estimate_is_monotonic_in_every_load_term() -> None:
    """PERFORMANCE 13: monotonic in objects, frames and detector batch."""
    p = profiles()["rtx_a4500"]
    base = roto_pass(p, 2, 100, "text", 2).peak_gb
    assert roto_pass(p, 3, 100, "text", 2).peak_gb > base
    assert roto_pass(p, 2, 101, "text", 2).peak_gb > base
    assert roto_pass(p, 2, 100, "text", 3).peak_gb > base
    assert roto_pass(p, 2, 100, "click", 8).peak_gb < base  # click passes have no detector


def test_budget_is_vram_minus_reserve() -> None:
    p = profiles()["rtx_a4500"]
    e = roto_pass(p, 4, 240, reserve_gb=1.5)
    assert e.budget_gb == 18.5 and e.fits  # 15.5 GB, measured 15.7
    assert not roto_pass(p, 4, 500, reserve_gb=1.5).fits  # B2: OOM near frame 360
    assert roto_pass(p, 4, 500, vram_gb=32.0).fits  # decision 0006: fits a 5090


def test_max_chunk_len_picks_the_longest_window_that_fits() -> None:
    """Decision 0006 item 4: the estimator picks the chunk length under the PRF-R02 ceiling."""
    p = profiles()["rtx_a4500"]
    n = max_chunk_len(p, 4, ceiling=500)
    assert n is not None and roto_pass(p, 4, n).fits and not roto_pass(p, 4, n + 1).fits
    assert 300 < n < 400  # B2: 4 objects OOM near frame 360 under a 17.4 GB cap
    assert max_chunk_len(p, 4, ceiling=200) == 200
    assert max_chunk_len(p, 1, ceiling=500) == 500
    assert max_chunk_len(p, 128, ceiling=500) is None  # not even 40 frames fit


def test_unknown_gpu_uses_the_closest_profile_unmeasured() -> None:
    assert profile_for("nvidia rtx a4500", 20.0).measured
    p = profile_for("NVIDIA GeForce RTX 5090", 32.0)
    assert not p.measured and p.name == "rtx_a4500" and p.vram_gb == 32.0
    assert not roto_pass(p, 1, 100).measured


def test_bad_load_refused() -> None:
    with pytest.raises(ValueError):
        roto_pass(profiles()["rtx_a4500"], 0, 100)
