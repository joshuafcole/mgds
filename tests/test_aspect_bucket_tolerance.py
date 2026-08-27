"""`bucket_aspect_tolerance` -- merging near-identical aspect buckets.

Every aspect bucket is a separate batch, so every bucket pays drop-last. On a
small dataset a bucket can hold fewer images than one batch and contribute
nothing at all. Buckets that differ by e.g. 1.3333 vs 1.3125 are not
meaningfully different crops, so collapsing them recovers those samples.

The default of 0 must reproduce the exact current bucket set.
"""

import pytest

from mgds.pipelineModules.AspectBucketing import AspectBucketing

TARGET_RESOLUTION = 512


def _module(tolerance: float) -> AspectBucketing:
    return AspectBucketing(
        quantization=64,
        resolution_in_name="resolution",
        target_resolution_in_name="target_resolution",
        enable_target_resolutions_override_in_name="enable_override",
        target_resolutions_override_in_name="override",
        target_frames_in_name="target_frames",
        frame_dim_enabled=False,
        scale_resolution_out_name="scale_resolution",
        crop_resolution_out_name="crop_resolution",
        possible_resolutions_out_name="possible_resolutions",
        bucket_aspect_tolerance=tolerance,
    )


def _collapse(tolerance: float, resolutions: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return _module(tolerance)._AspectBucketing__collapse_close_aspects(resolutions)


def _buckets(tolerance: float) -> list[tuple[int, int]]:
    resolutions, _, _ = _module(tolerance)._AspectBucketing__create_automatic_buckets([TARGET_RESOLUTION])
    return sorted(resolutions[TARGET_RESOLUTION])


def test_default_is_zero_and_changes_no_bucket():
    """The knob must be opt-in: the default bucket set is byte-identical."""
    default_module = AspectBucketing(
        quantization=64,
        resolution_in_name="resolution",
        target_resolution_in_name="target_resolution",
        enable_target_resolutions_override_in_name="enable_override",
        target_resolutions_override_in_name="override",
        target_frames_in_name="target_frames",
        frame_dim_enabled=False,
        scale_resolution_out_name="scale_resolution",
        crop_resolution_out_name="crop_resolution",
        possible_resolutions_out_name="possible_resolutions",
    )
    assert default_module.bucket_aspect_tolerance == 0.0

    unchanged, _, _ = default_module._AspectBucketing__create_automatic_buckets([TARGET_RESOLUTION])
    assert sorted(unchanged[TARGET_RESOLUTION]) == _buckets(0.0)


def test_zero_tolerance_short_circuits():
    resolutions = [(512, 512), (512, 576), (448, 640)]
    assert _collapse(0.0, resolutions) == resolutions


def test_a_tolerance_spanning_nothing_is_a_no_op():
    # aspects 2.0, 1.0, 0.5 -- no two within 0.01
    resolutions = [(1024, 512), (512, 512), (256, 512)]
    assert sorted(_collapse(0.01, resolutions)) == sorted(resolutions)


def test_close_aspects_collapse_to_one_bucket():
    # aspects 1.0 and 1.0156... -- within 0.02
    resolutions = [(512, 512), (520, 512)]
    collapsed = _collapse(0.02, resolutions)
    assert len(collapsed) == 1
    assert collapsed[0] in resolutions


def test_exactly_at_the_tolerance_is_included():
    """The comparison is `<=`, so a difference equal to the tolerance merges."""
    resolutions = [(512, 512), (768, 512)]  # aspects 1.0 and 1.5, difference exactly 0.5
    assert len(_collapse(0.5, resolutions)) == 1
    assert len(_collapse(0.49, resolutions)) == 2


def test_groups_are_anchored_so_the_spread_never_exceeds_the_tolerance():
    """Chaining off the previous member would merge all four of these.

    Aspects 1.00, 1.05, 1.10, 1.15: each is within 0.06 of the one before it, so
    single-link grouping yields one bucket spanning 0.15 -- two and a half times
    the tolerance the caller asked for. Anchoring on the group's narrowest member
    bounds every group by the tolerance itself.
    """
    resolutions = [(100, 100), (105, 100), (110, 100), (115, 100)]
    tolerance = 0.06

    groups = _collapse(tolerance, resolutions)
    assert len(groups) > 1, "single-link chaining would have merged all four"

    # every input must land within the tolerance of some surviving representative
    for h, w in resolutions:
        assert min(abs(h / w - rh / rw) for rh, rw in groups) <= tolerance


def test_a_generous_tolerance_reduces_the_real_bucket_set():
    baseline = _buckets(0.0)
    collapsed = _buckets(0.25)

    assert len(collapsed) < len(baseline)
    assert set(collapsed) <= set(baseline), "collapsing must pick survivors, not invent resolutions"


@pytest.mark.parametrize("tolerance", [-1.0, -0.0001])
def test_a_negative_tolerance_is_clamped_to_zero(tolerance: float):
    assert _module(tolerance).bucket_aspect_tolerance == 0.0
