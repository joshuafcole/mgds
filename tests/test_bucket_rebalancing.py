"""Unit tests for the pure aspect-bucket rebalancing core.

These exercise ``mgds.util.bucketRebalancing`` in isolation -- no torch, no VAE,
no CUDA -- so they run anywhere the package is importable.
"""

import pytest

from mgds.util.bucketRebalancing import (
    BORROW,
    BORROW_COPY,
    CANONICAL_RUNG_ASPECTS,
    DONATE,
    DROP,
    REPEAT,
    BucketTier,
    assign_nearest_rung,
    batch_aligned_target,
    build_bucket_resolutions,
    clamp_resolution_to_max,
    collapse_close_aspects,
    collapse_close_aspects_map,
    format_aspect,
    format_histogram,
    group_effective_rungs,
    nearest_rung,
    nearest_rung_resolution,
    plan_bucket_sample_selection,
    plan_rebalance,
    realized_bucket_batches,
    select_tier,
)


# --------------------------------------------------------------------------- #
# BucketTier validation
# --------------------------------------------------------------------------- #

def test_bucket_tier_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        BucketTier(max_size=4, strategy="explode")


def test_bucket_tier_rejects_negative_max_size():
    with pytest.raises(ValueError):
        BucketTier(max_size=-1, strategy=DROP)


def test_bucket_tier_defaults_to_move_mode():
    assert BucketTier(max_size=4, strategy=BORROW).mode == "move"


# --------------------------------------------------------------------------- #
# batch_aligned_target
# --------------------------------------------------------------------------- #

def test_batch_aligned_target_batch_one_is_identity():
    for pop in (0, 1, 3, 7, 100):
        assert batch_aligned_target(pop, 1) == pop


def test_batch_aligned_target_rounds_up_to_multiple():
    assert batch_aligned_target(0, 4) == 0
    assert batch_aligned_target(1, 4) == 4
    assert batch_aligned_target(4, 4) == 4
    assert batch_aligned_target(5, 4) == 8
    assert batch_aligned_target(1, 8) == 8
    assert batch_aligned_target(8, 8) == 8
    assert batch_aligned_target(9, 8) == 16
    assert batch_aligned_target(3, 2) == 4
    assert batch_aligned_target(2, 2) == 2


def test_batch_aligned_target_nonpositive_population_is_zero():
    assert batch_aligned_target(0, 4) == 0
    assert batch_aligned_target(-3, 4) == 0


# --------------------------------------------------------------------------- #
# assign_nearest_rung
# --------------------------------------------------------------------------- #

def test_assign_nearest_rung_picks_closest():
    rungs = [0.5, 1.0, 2.0]
    assert assign_nearest_rung(0.9, rungs) == 1
    assert assign_nearest_rung(0.4, rungs) == 0
    assert assign_nearest_rung(5.0, rungs) == 2


def test_assign_nearest_rung_ties_to_lower_index():
    rungs = [1.0, 2.0]
    assert assign_nearest_rung(1.5, rungs) == 0


def test_canonical_rungs_are_sorted_and_deduped():
    """A rung index must name exactly one aspect. The square rung is its own
    inverse, so without deduping it would appear twice and one of the two copies
    could never be reached by nearest-match."""
    assert CANONICAL_RUNG_ASPECTS == sorted(CANONICAL_RUNG_ASPECTS)
    assert len(CANONICAL_RUNG_ASPECTS) == len(set(CANONICAL_RUNG_ASPECTS))
    for rung, aspect in enumerate(CANONICAL_RUNG_ASPECTS):
        assert nearest_rung(aspect) == rung, "every rung must be reachable by its own aspect"


# --------------------------------------------------------------------------- #
# select_tier (ascending first-match boundaries)
# --------------------------------------------------------------------------- #

def _example_tiers():
    # deliberately unsorted, to confirm select_tier's callers sort ascending
    return [
        BucketTier(max_size=10, strategy=BORROW),
        BucketTier(max_size=2, strategy=DROP),
        BucketTier(max_size=6, strategy=DONATE),
    ]


def test_select_tier_first_match_wins_ascending():
    tiers = sorted(_example_tiers(), key=lambda t: t.max_size)
    assert select_tier(0, tiers).strategy == DROP
    assert select_tier(1, tiers).strategy == DROP
    # boundary: p == max_size is NOT below the threshold
    assert select_tier(2, tiers).strategy == DONATE
    assert select_tier(5, tiers).strategy == DONATE
    assert select_tier(6, tiers).strategy == BORROW
    assert select_tier(9, tiers).strategy == BORROW
    assert select_tier(10, tiers) is None
    assert select_tier(50, tiers) is None


# --------------------------------------------------------------------------- #
# plan_rebalance -- identity / no-op cases
# --------------------------------------------------------------------------- #

def test_plan_no_rungs_is_identity():
    plan = plan_rebalance([1.0, 1.0, 2.0], [], [], batch_size=4)
    assert plan.keep == [True, True, True]
    assert plan.override_rung == [None, None, None]
    assert plan.repeat == [1, 1, 1]
    assert plan.populations == {}


def test_plan_no_tiers_counts_but_does_not_change():
    aspects = [1.0, 1.0, 1.0, 2.0]
    plan = plan_rebalance(aspects, [1.0, 2.0], [], batch_size=4)
    assert plan.keep == [True] * 4
    assert plan.override_rung == [None] * 4
    assert plan.repeat == [1] * 4
    assert plan.populations == {0: 3, 1: 1}


# --------------------------------------------------------------------------- #
# plan_rebalance -- drop
# --------------------------------------------------------------------------- #

def test_plan_drop_flags_subthreshold_rung_only():
    aspects = [1.0, 1.0, 1.0, 1.0, 2.0]  # rung0 x4, rung1 x1
    tiers = [BucketTier(max_size=2, strategy=DROP)]
    plan = plan_rebalance(aspects, [1.0, 2.0], tiers, batch_size=2)
    assert plan.keep == [True, True, True, True, False]
    assert plan.override_rung == [None] * 5
    assert plan.repeat == [1] * 5


# --------------------------------------------------------------------------- #
# plan_rebalance -- donate
# --------------------------------------------------------------------------- #

def test_plan_donate_reassigns_to_nearest_surviving_rung():
    # rungs 1.0 (x8 keep), 2.0 (x3 donate), 4.0 (x8 keep)
    aspects = [1.0] * 8 + [2.0] * 3 + [4.0] * 8
    rungs = [1.0, 2.0, 4.0]
    tiers = [BucketTier(max_size=6, strategy=DONATE)]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=2)

    # the three 2.0 items snap to the nearest surviving rung, 1.0 (index 0)
    for i in (8, 9, 10):
        assert plan.override_rung[i] == 0
    assert all(plan.keep)
    assert plan.repeat == [1] * len(aspects)
    assert plan.override_rung[:8] == [None] * 8
    assert plan.override_rung[11:] == [None] * 8


# --------------------------------------------------------------------------- #
# plan_rebalance -- borrow (move)
# --------------------------------------------------------------------------- #

def test_plan_borrow_move_fills_recipient_to_batch_multiple():
    aspects = [1.0] * 10 + [2.0] * 3  # rung0 keep x10, rung1 borrow x3
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW)]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)

    # rung1 had 3 -> needs 1 more to reach the next batch multiple (4)
    moved = [i for i, ov in enumerate(plan.override_rung) if ov == 1]
    assert len(moved) == 1, "exactly one donor item should move to the 2.0 rung"
    assert moved[0] < 10, "moved item must come from the 1.0 (donor) rung"
    assert plan.override_rung[10:] == [None, None, None]
    assert all(plan.keep)


def test_plan_borrow_move_is_deterministic():
    aspects = [1.0] * 10 + [2.0] * 3
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW)]
    a = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    b = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    assert a.override_rung == b.override_rung
    assert a.keep == b.keep


def test_plan_borrow_does_not_deplete_donor_below_batch():
    # donor holds exactly one batch -> nothing is borrowable
    aspects = [1.0] * 4 + [2.0] * 2
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=4, strategy=BORROW)]  # 4 not < 4 -> rung0 KEEP
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    assert all(ov != 1 for ov in plan.override_rung)
    assert any("no donor surplus" in line for line in plan.actions)


def test_plan_borrow_copy_fills_via_duplicates_without_touching_donor():
    aspects = [1.0] * 10 + [2.0] * 3
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW, mode=BORROW_COPY)]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)

    # copy never moves anyone: no overrides, no drops, no repeats
    assert plan.override_rung == [None] * 13
    assert all(plan.keep)
    assert plan.repeat == [1] * 13

    # one duplicate is minted to lift the borrow rung 3 -> 4
    assert len(plan.copies) == 1
    donor, rung = plan.copies[0]
    assert donor < 10, "copy donor must be a native 1.0 (keep) item"
    assert rung == 1, "duplicate is minted into the borrow rung"
    assert any("copies from neighbors" in line for line in plan.actions)


def test_plan_borrow_copy_does_not_deplete_small_donor():
    # donor rung holds exactly one batch: move could not borrow, but copy can,
    # because it never removes the donor's originals.
    aspects = [1.0] * 4 + [2.0] * 2
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=4, strategy=BORROW, mode=BORROW_COPY)]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)

    assert len(plan.copies) == 2
    assert all(donor < 4 and rung == 1 for donor, rung in plan.copies)
    assert all(plan.keep)
    assert plan.override_rung == [None] * 6


def test_plan_borrow_copy_uses_distinct_donors_within_a_rung():
    aspects = [1.0] * 10 + [2.0] * 1  # rung1 needs 3 copies to reach 4
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW, mode=BORROW_COPY)]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    donors = [donor for donor, _ in plan.copies]
    assert len(plan.copies) == 3
    assert len(set(donors)) == 3, "each copy should re-crop a distinct donor image"


def test_plan_borrow_copy_is_deterministic():
    aspects = [1.0] * 10 + [2.0] * 3
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW, mode=BORROW_COPY)]
    a = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    b = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    assert a.copies == b.copies


# --------------------------------------------------------------------------- #
# plan_rebalance -- repeat
# --------------------------------------------------------------------------- #

def test_plan_repeat_reaches_batch_aligned_target():
    aspects = [1.0] * 3
    tiers = [BucketTier(max_size=6, strategy=REPEAT)]
    plan = plan_rebalance(aspects, [1.0], tiers, batch_size=4)
    assert sum(plan.repeat) == 4
    assert sorted(plan.repeat) == [1, 1, 2]
    assert all(plan.keep)


def test_plan_repeat_large_fill_distributes_evenly():
    aspects = [1.0] * 3
    tiers = [BucketTier(max_size=10, strategy=REPEAT)]
    plan = plan_rebalance(aspects, [1.0], tiers, batch_size=8)
    assert sum(plan.repeat) == 8
    assert sorted(plan.repeat) == [2, 3, 3]


# --------------------------------------------------------------------------- #
# plan_rebalance -- combined multi-tier scenario
# --------------------------------------------------------------------------- #

def test_plan_multi_tier_drop_donate_borrow_together():
    # rung0 (0.5) x1   -> drop   (<2)
    # rung1 (1.0) x20  -> keep   (>=10)
    # rung2 (1.5) x4   -> donate (<6)  -> nearest surviving rung (1.0)
    # rung3 (2.0) x7   -> borrow (<10) -> fill to 8 from rung1
    aspects = [0.5] * 1 + [1.0] * 20 + [1.5] * 4 + [2.0] * 7
    rungs = [0.5, 1.0, 1.5, 2.0]
    tiers = [
        BucketTier(max_size=2, strategy=DROP),
        BucketTier(max_size=6, strategy=DONATE),
        BucketTier(max_size=10, strategy=BORROW),
    ]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)

    # the populations snapshot is pre-rebalance
    assert plan.populations == {0: 1, 1: 20, 2: 4, 3: 7}

    assert plan.keep[0] is False
    assert all(plan.keep[1:])

    donate_idxs = list(range(21, 25))
    for i in donate_idxs:
        assert plan.override_rung[i] == 1

    borrowed = [i for i, ov in enumerate(plan.override_rung) if ov == 3]
    assert len(borrowed) == 1
    assert 1 <= borrowed[0] <= 20, "borrowed item must be a native 1.0 (donor) item"

    # donated items are not also borrowed (their override is already set)
    assert all(plan.override_rung[i] == 1 for i in donate_idxs)


# --------------------------------------------------------------------------- #
# formatting helpers
# --------------------------------------------------------------------------- #

def test_format_aspect_portrait_and_landscape():
    assert format_aspect(1.0) == "1.00:1"
    assert format_aspect(2.0) == "2.00:1"
    assert format_aspect(0.5) == "1:2.00"


def test_format_histogram_renders_rows_sorted_by_aspect():
    out = format_histogram({1: 3, 0: 10}, [0.5, 2.0])
    lines = out.splitlines()
    assert len(lines) == 2
    assert "1:2.00" in lines[0]
    assert "2.00:1" in lines[1]
    assert "#" in out


def test_format_histogram_empty():
    assert "no populated buckets" in format_histogram({}, [])


# --------------------------------------------------------------------------- #
# collapse_close_aspects / _map -- the shared tolerance primitive
# --------------------------------------------------------------------------- #

def test_collapse_list_and_map_agree():
    resolutions = [(512, 512), (448, 576), (448, 640), (384, 704), (576, 448)]
    for tolerance in (0.0, 0.05, 0.1, 0.3):
        collapsed_map = collapse_close_aspects_map(resolutions, tolerance)
        survivors = collapse_close_aspects(resolutions, tolerance)
        assert set(collapsed_map.values()) <= set(survivors)
        assert set(collapsed_map) == set(resolutions), "every input must be mapped"


def test_collapse_map_groups_are_anchored_so_the_spread_never_exceeds_tolerance():
    """The map is now the primitive behind ``bucket_aspect_tolerance``, so it must
    keep that knob's promise: a group is bounded by its *anchor*, not by the member
    added before it.

    Aspects 1.00, 1.05, 1.10, 1.15 are each within 0.06 of the one before, so
    single-link chaining collapses all four into one group spanning 0.15 -- two and
    a half times what the caller asked for.
    """
    resolutions = [(100, 100), (105, 100), (110, 100), (115, 100)]
    tolerance = 0.06

    collapsed = collapse_close_aspects_map(resolutions, tolerance)
    assert len(set(collapsed.values())) > 1, "single-link chaining would have merged all four"
    for (h, w), (rh, rw) in collapsed.items():
        assert abs(h / w - rh / rw) <= tolerance, "every member must be within tolerance of its representative"


# --------------------------------------------------------------------------- #
# max_resolution cap (clamp extreme aspect rungs to a model's positional range)
# --------------------------------------------------------------------------- #

def test_clamp_resolution_within_cap_is_identity():
    res = (1024.0, 1536.0)
    assert clamp_resolution_to_max(res, 2048) is res


def test_clamp_resolution_scales_down_preserving_aspect():
    h, w = clamp_resolution_to_max((1088.0, 2176.0), 2048)
    assert max(h, w) == 2048
    assert abs((w / h) - 2.0) < 1e-9  # aspect preserved


def test_build_bucket_resolutions_caps_long_edge():
    # Without a cap the 1536 budget produces buckets whose long edge exceeds 2048;
    # with the cap none may (this is what overruns a bounded positional-embedding
    # table).
    uncapped, _, _ = build_bucket_resolutions([1536], quantization=64, aspect_tolerance=0.0)
    assert any(max(r) > 2048 for r in uncapped[1536])

    capped, _, _ = build_bucket_resolutions([1536], quantization=64, aspect_tolerance=0.0, max_resolution=2048)
    assert all(max(r) <= 2048 for r in capped[1536])
    # the cap is a multiple of the quantization, so capped edges land exactly on it
    assert max(max(r) for r in capped[1536]) == 2048
    # every dim stays quantization-aligned (latent-patch safe)
    assert all(h % 64 == 0 and w % 64 == 0 for h, w in capped[1536])


def test_build_bucket_resolutions_uncapped_unchanged():
    a, _, _ = build_bucket_resolutions([1024], quantization=64, aspect_tolerance=0.0)
    b, _, _ = build_bucket_resolutions([1024], quantization=64, aspect_tolerance=0.0, max_resolution=None)
    assert sorted(a[1024]) == sorted(b[1024])


# --------------------------------------------------------------------------- #
# budget-invariance of the plan (the regression this vocabulary exists for)
# --------------------------------------------------------------------------- #

# The config from the run that exposed the bug: two budgets whose quantized ladders
# disagree badly at quantization 64.
_REGRESSION_BUDGETS = [512, 960]
_REGRESSION_QUANT = 64
_REGRESSION_TOL = 0.1


def _rung_of(plan, index, aspect):
    """Where item ``index`` actually trains: its override rung, else its native one."""
    override = plan.override_rung[index]
    return override if override is not None else nearest_rung(aspect)


def test_rung_resolutions_cover_every_canonical_rung():
    _, _, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    for budget in _REGRESSION_BUDGETS:
        assert len(rung_resolutions[budget]) == len(CANONICAL_RUNG_ASPECTS), \
            "every rung must render to exactly one crop at every budget"


def test_rung_routing_does_not_split_a_rung_that_aspect_snapping_splits():
    """THE invariant, stated so that it can actually fail.

    A bucket may pool several rungs (quantization and tolerance merge neighbours,
    and merge *different* neighbours at each budget) but a rung must never span two
    buckets -- otherwise a rung's planned population splits and the planner's "this
    rung now holds a full batch" guarantee evaporates.

    The test carries its own positive control. Snapping an image by nearest *aspect*
    against the budget's own quantized ladder -- what this code used to do -- is
    measured here and really does split rungs (9 of 17 at 512, 10 of 17 at 960 with
    these settings). Routing by rung *index* splits none. Without the control the
    second assertion is vacuous: ``rung_resolutions[budget][rung]`` is a lookup keyed
    by rung, so on its own it can only ever return one bucket per rung.
    """
    _, aspects_by_budget, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    # a dense sweep of aspects, so every rung basin is populated
    sweep = [0.2 + i * 0.005 for i in range(int((5.0 - 0.2) / 0.005))]

    for budget in _REGRESSION_BUDGETS:
        buckets = build_bucket_resolutions(
            [budget], _REGRESSION_QUANT, _REGRESSION_TOL
        )[0][budget]

        # positive control: the old aspect-float snap splits rungs across buckets
        snapped: dict[int, set] = {}
        for aspect in sweep:
            rung = nearest_rung(aspect)
            bucket = buckets[assign_nearest_rung(aspect, aspects_by_budget[budget])]
            snapped.setdefault(rung, set()).add(bucket)
        assert any(len(found) > 1 for found in snapped.values()), (
            f"budget {budget}: the control did not reproduce the split, so the "
            f"assertion below proves nothing"
        )

        # the shipped routing: one bucket per rung, at every budget
        routed: dict[int, set] = {}
        for aspect in sweep:
            rung = nearest_rung(aspect)
            routed.setdefault(rung, set()).add(rung_resolutions[budget][rung])
        split = {rung: found for rung, found in routed.items() if len(found) > 1}
        assert not split, f"budget {budget}: rungs split across buckets: {split}"


def test_planned_populations_survive_into_every_budget():
    """The end-to-end form: a rung the planner lifts to a full batch must hold a full
    batch at *every* budget. Previously the borrow was announced and then partly
    undone by the snap, leaving the bucket under batch_size and dropped whole."""
    _, _, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    batch_size = 8
    # a sparse rung that must borrow, plus a fat donor rung
    aspects = [1.0] * 6 + [0.66] * 13 + [1.3] * 5 + [1.5] * 8
    tiers = [BucketTier(max_size=2, strategy=DONATE), BucketTier(max_size=8, strategy=BORROW)]
    plan = plan_rebalance(aspects, CANONICAL_RUNG_ASPECTS, tiers, batch_size)

    planned: dict[int, int] = {}
    for i, aspect in enumerate(aspects):
        if not plan.keep[i]:
            continue
        rung = _rung_of(plan, i, aspect)
        planned[rung] = planned.get(rung, 0) + plan.repeat[i]

    # the borrow actually happened, so there is something to preserve
    assert any(count >= batch_size for count in planned.values())

    for budget in _REGRESSION_BUDGETS:
        realized: dict[tuple[int, int], int] = {}
        for i, aspect in enumerate(aspects):
            if not plan.keep[i]:
                continue
            bucket = rung_resolutions[budget][_rung_of(plan, i, aspect)]
            realized[bucket] = realized.get(bucket, 0) + plan.repeat[i]

        for bucket, count in realized.items():
            contributors = sum(
                population
                for rung, population in planned.items()
                if rung_resolutions[budget][rung] == bucket
            )
            assert count == contributors, (
                f"budget {budget}: bucket {bucket} realized {count} but its rungs "
                f"planned {contributors} -- a rung leaked into another bucket"
            )
        # and no planned-full rung fell back under a full batch
        for rung, population in planned.items():
            if population >= batch_size:
                bucket = rung_resolutions[budget][rung]
                assert realized[bucket] >= batch_size, (
                    f"budget {budget}: rung {rung} was planned to {population} but its "
                    f"bucket {bucket} realized {realized[bucket]} -- under batch_size"
                )


def test_effective_rungs_pool_only_what_no_budget_can_separate():
    """Coarsening must be conservative: two rungs may be planned as one unit only if
    EVERY budget renders them to the same crop. Merged at one budget and split at
    another means they really are two buckets at the second, each needing a full
    batch of its own."""
    _, _, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    effective = group_effective_rungs(rung_resolutions)

    for rung_a in range(len(CANONICAL_RUNG_ASPECTS)):
        for rung_b in range(len(CANONICAL_RUNG_ASPECTS)):
            pooled = effective.of_canonical[rung_a] == effective.of_canonical[rung_b]
            same_everywhere = all(
                rung_resolutions[budget][rung_a] == rung_resolutions[budget][rung_b]
                for budget in _REGRESSION_BUDGETS
            )
            assert pooled == same_everywhere, (
                f"rungs {rung_a}/{rung_b}: pooled={pooled} but "
                f"identical-at-every-budget={same_everywhere}"
            )


def test_effective_rung_representative_renders_like_its_whole_group():
    """The wire carries one canonical rung per effective group, so that member must
    stand in for every other -- at every budget."""
    _, _, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    effective = group_effective_rungs(rung_resolutions)
    assert len(effective.canonical) == len(effective.aspects)

    for rung, group in enumerate(effective.of_canonical):
        representative = effective.canonical[group]
        for budget in _REGRESSION_BUDGETS:
            assert rung_resolutions[budget][rung] == rung_resolutions[budget][representative], (
                f"budget {budget}: rung {rung} does not render like its representative "
                f"{representative}, so the emitted override would move the image"
            )


def test_effective_rungs_are_no_finer_than_the_buckets():
    """The point of the coarsening: planning units must not outnumber the buckets they
    have to fill, or a bucket's population gets split across units and each looks
    sparser than it is (which triggers borrows that were never needed)."""
    resolutions, _, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    effective = group_effective_rungs(rung_resolutions)
    for budget in _REGRESSION_BUDGETS:
        assert len(effective.aspects) >= len(resolutions[budget]), \
            "a budget cannot have more buckets than there are planning units"
    assert len(effective.aspects) <= len(CANONICAL_RUNG_ASPECTS)


def test_effective_rungs_classify_through_the_canonical_ladder():
    """``classify`` must route an aspect through the canonical rung, never match it
    against the effective representatives directly -- otherwise an item and its rung
    are decided by two different comparisons."""
    _, _, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    effective = group_effective_rungs(rung_resolutions)
    for aspect in (0.25, 0.4, 0.66, 1.0, 1.3, 2.0, 4.0):
        assert effective.classify(aspect) == effective.of_canonical[nearest_rung(aspect)]


# --------------------------------------------------------------------------- #
# plan_bucket_sample_selection -- bucket-aware whole-batch selection
# --------------------------------------------------------------------------- #

BATCH = 4


def _per_bucket_totals(selection):
    totals = {}
    for by_bucket in selection.values():
        for bucket, count in by_bucket.items():
            totals[bucket] = totals.get(bucket, 0) + count
    return totals


def test_select_take_all_reproduces_drop_last():
    # budget None ("take all whole batches") == plain drop-last: a 10-image bucket
    # yields two whole batches (8) and the remainder of 2 is dropped.
    pops = {"g": {"sq": 10}}
    sel = plan_bucket_sample_selection(pops, {"g": None}, BATCH)
    assert sel["g"]["sq"] == 8
    assert realized_bucket_batches(sel, BATCH) == {"sq": 2}


def test_select_excludes_sub_batch_bucket():
    # a bucket below batch_size can never form a batch -> excluded entirely, never
    # partially selected.
    pops = {"g": {"sq": 8, "wide": 3}}
    sel = plan_bucket_sample_selection(pops, {"g": None}, BATCH)
    assert sel["g"]["sq"] == 8
    assert sel["g"]["wide"] == 0
    assert "wide" not in realized_bucket_batches(sel, BATCH)


def test_select_samples_budget_rounds_to_whole_batches():
    # SAMPLES N=10 from one 100-image bucket -> ~10 rounded to a batch boundary.
    pops = {"g": {"sq": 100}}
    sel = plan_bucket_sample_selection(pops, {"g": 10}, BATCH)
    assert sel["g"]["sq"] % BATCH == 0
    assert sel["g"]["sq"] == 8  # round(10/4) == 2 batches (banker's rounding)
    assert sel["g"]["sq"] <= 100


def test_select_every_bucket_total_is_batch_multiple():
    pops = {"g": {"sq": 40, "tall": 24, "wide": 16}}
    sel = plan_bucket_sample_selection(pops, {"g": 20}, BATCH)
    for bucket, total in _per_bucket_totals(sel).items():
        assert total % BATCH == 0, (bucket, total)


def test_select_preserves_cross_concept_mixing():
    # two concepts share the "sq" bucket; the per-bucket global count must be a
    # whole-batch multiple AND both concepts must contribute (mixing preserved,
    # not forced concept-homogeneous).
    pops = {"a": {"sq": 10}, "b": {"sq": 10}}
    sel = plan_bucket_sample_selection(pops, {"a": None, "b": None}, BATCH)
    total = sel["a"]["sq"] + sel["b"]["sq"]
    assert total % BATCH == 0
    assert total == 20  # 20 // 4 == 5 whole batches, nothing dropped
    assert sel["a"]["sq"] > 0 and sel["b"]["sq"] > 0


def test_select_cross_concept_rescues_shared_bucket():
    # neither concept alone fills a batch in "wide" (2 + 2), but pooled they make
    # one whole batch -> the shared bucket is selected. Mixing is what saves it.
    pops = {"a": {"wide": 2}, "b": {"wide": 2}}
    sel = plan_bucket_sample_selection(pops, {"a": None, "b": None}, BATCH)
    assert sel["a"]["wide"] + sel["b"]["wide"] == BATCH


def test_select_caps_at_availability():
    # a generous budget cannot draw more than a bucket holds (floored to batches).
    pops = {"g": {"sq": 9}}
    sel = plan_bucket_sample_selection(pops, {"g": 1000}, BATCH)
    assert sel["g"]["sq"] == 8  # floor(9/4)*4


def test_select_is_deterministic_in_its_inputs():
    """The per-bucket batch *count* must be stable across epochs; only which
    members are drawn may rotate."""
    pops = {"a": {"sq": 37, "tall": 19}, "b": {"sq": 11}}
    budgets = {"a": 24, "b": None}
    first = plan_bucket_sample_selection(pops, budgets, BATCH)
    for _ in range(5):
        assert plan_bucket_sample_selection(pops, budgets, BATCH) == first


def test_realized_bucket_batches_sums_steps_per_epoch():
    pops = {"g": {"sq": 40, "tall": 24}}
    sel = plan_bucket_sample_selection(pops, {"g": None}, BATCH)
    batches = realized_bucket_batches(sel, BATCH)
    assert batches == {"sq": 10, "tall": 6}
    assert sum(batches.values()) == 16  # steps_per_epoch (micro-batches)


def test_nearest_rung_resolution_is_the_shared_snap_point():
    """The helper an external step-count predictor uses must return exactly what
    AspectBucketing's own routing does, or the two drift apart silently."""
    _, _, rung_resolutions = build_bucket_resolutions(
        _REGRESSION_BUDGETS, _REGRESSION_QUANT, _REGRESSION_TOL
    )
    for aspect in (0.25, 0.4, 0.66, 1.0, 1.3, 2.0, 4.0):
        for budget in _REGRESSION_BUDGETS:
            assert nearest_rung_resolution(aspect, budget, rung_resolutions) == \
                   rung_resolutions[budget][nearest_rung(aspect)]


def test_select_splits_a_budget_in_proportion_to_population():
    """A SAMPLES budget must be shared across buckets in proportion to how many
    images each holds, not split evenly between them.

    The looser assertions above (every total is a batch multiple, the total is
    near the budget) all hold just as well for an even split, so none of them
    can tell a proportional draw from a uniform one. These numbers can: a bucket
    with ten times the population must draw ten times as much.
    """
    pops = {"g": {"big": 80, "small": 8}}
    sel = plan_bucket_sample_selection(pops, {"g": 44}, BATCH)
    assert sel["g"]["big"] == 40   # 44 * 80/88 -> 10 batches
    assert sel["g"]["small"] == 4  # 44 *  8/88 ->  1 batch
