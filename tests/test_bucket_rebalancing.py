"""Unit tests for the pure aspect-bucket rebalancing core.

These exercise ``mgds.util.bucketRebalancing`` in isolation -- no torch, no VAE,
no CUDA -- so they run anywhere the package is importable. Run either with
``pytest tests/test_bucket_rebalancing.py`` or directly: ``python
tests/test_bucket_rebalancing.py`` (the ``__main__`` block discovers and runs
every ``test_*`` function, mirroring ``tests/test_main.py``'s convention).
"""

from mgds.util.bucketRebalancing import (
    BORROW,
    BORROW_COPY,
    DONATE,
    DROP,
    REPEAT,
    BucketTier,
    assign_nearest_rung,
    batch_aligned_target,
    build_bucket_resolutions,
    clamp_resolution_to_max,
    format_aspect,
    format_histogram,
    plan_bucket_sample_selection,
    plan_rebalance,
    realized_bucket_batches,
    select_tier,
)


# --------------------------------------------------------------------------- #
# BucketTier validation
# --------------------------------------------------------------------------- #

def test_bucket_tier_rejects_unknown_strategy():
    raised = False
    try:
        BucketTier(max_size=4, strategy="explode")
    except ValueError:
        raised = True
    assert raised, "unknown strategy should raise ValueError"


def test_bucket_tier_rejects_negative_max_size():
    raised = False
    try:
        BucketTier(max_size=-1, strategy=DROP)
    except ValueError:
        raised = True
    assert raised, "negative max_size should raise ValueError"


def test_bucket_tier_defaults_to_move_mode():
    assert BucketTier(max_size=4, strategy=BORROW).mode == "move"


# --------------------------------------------------------------------------- #
# batch_aligned_target
# --------------------------------------------------------------------------- #

def test_batch_aligned_target_batch_one_is_identity():
    for pop in (0, 1, 3, 7, 100):
        assert batch_aligned_target(pop, 1) == pop


def test_batch_aligned_target_rounds_up_to_multiple():
    # batch_size 4
    assert batch_aligned_target(0, 4) == 0
    assert batch_aligned_target(1, 4) == 4
    assert batch_aligned_target(4, 4) == 4
    assert batch_aligned_target(5, 4) == 8
    # batch_size 8
    assert batch_aligned_target(1, 8) == 8
    assert batch_aligned_target(8, 8) == 8
    assert batch_aligned_target(9, 8) == 16
    # batch_size 2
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
    assert assign_nearest_rung(0.9, rungs) == 1  # 0.9: Δ0.4 to 0.5, Δ0.1 to 1.0
    assert assign_nearest_rung(0.4, rungs) == 0
    assert assign_nearest_rung(5.0, rungs) == 2


def test_assign_nearest_rung_ties_to_lower_index():
    rungs = [1.0, 2.0]
    # 1.5 is equidistant -> lower index wins
    assert assign_nearest_rung(1.5, rungs) == 0


# --------------------------------------------------------------------------- #
# select_tier (ascending first-match boundaries)
# --------------------------------------------------------------------------- #

def _example_tiers():
    # deliberately unsorted to confirm plan_rebalance/select_tier sort ascending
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
    assert plan.override_aspect == [None, None, None]
    assert plan.repeat == [1, 1, 1]
    assert plan.populations == {}


def test_plan_no_tiers_counts_but_does_not_change():
    aspects = [1.0, 1.0, 1.0, 2.0]
    plan = plan_rebalance(aspects, [1.0, 2.0], [], batch_size=4)
    assert plan.keep == [True] * 4
    assert plan.override_aspect == [None] * 4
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
    assert plan.override_aspect == [None] * 5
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

    # the three 2.0 items (indices 8,9,10) snap to nearest surviving rung 1.0
    for i in (8, 9, 10):
        assert plan.override_aspect[i] == 1.0
    # everyone kept; nothing repeated
    assert all(plan.keep)
    assert plan.repeat == [1] * len(aspects)
    # rung-0 and rung-2 native items untouched
    assert plan.override_aspect[:8] == [None] * 8
    assert plan.override_aspect[11:] == [None] * 8


# --------------------------------------------------------------------------- #
# plan_rebalance -- borrow (move)
# --------------------------------------------------------------------------- #

def test_plan_borrow_move_fills_recipient_to_batch_multiple():
    aspects = [1.0] * 10 + [2.0] * 3  # rung0 keep x10, rung1 borrow x3
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW)]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)

    # rung1 had 3 -> needs 1 more to reach the next batch multiple (4)
    moved = [i for i, ov in enumerate(plan.override_aspect) if ov == 2.0]
    assert len(moved) == 1, "exactly one donor item should move to the 2.0 rung"
    assert moved[0] < 10, "moved item must come from the 1.0 (donor) rung"
    # recipient native items keep their rung (no override)
    assert plan.override_aspect[10:] == [None, None, None]
    assert all(plan.keep)


def test_plan_borrow_move_is_deterministic():
    aspects = [1.0] * 10 + [2.0] * 3
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW)]
    a = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    b = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    assert a.override_aspect == b.override_aspect
    assert a.keep == b.keep


def test_plan_borrow_does_not_deplete_donor_below_batch():
    # donor has exactly one batch -> nothing borrowable
    aspects = [1.0] * 4 + [2.0] * 2  # rung0 x4, rung1 x2
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=4, strategy=BORROW)]  # 4 not < 4 -> rung0 KEEP
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)
    # rung0 stays at 4 (its floor); no item moved to 2.0
    assert all(ov != 2.0 for ov in plan.override_aspect)
    assert any("no donor surplus" in line for line in plan.actions)


def test_plan_borrow_copy_fills_via_duplicates_without_touching_donor():
    # rung0 (1.0) keep x10, rung1 (2.0) borrow-copy x3
    aspects = [1.0] * 10 + [2.0] * 3
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=6, strategy=BORROW, mode=BORROW_COPY)]
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)

    # copy never moves anyone: no overrides, no drops, no repeats
    assert plan.override_aspect == [None] * 13
    assert all(plan.keep)
    assert plan.repeat == [1] * 13

    # one duplicate is minted to lift the borrow rung 3 -> 4 (next batch multiple)
    assert len(plan.copies) == 1
    donor, aspect = plan.copies[0]
    assert donor < 10, "copy donor must be a native 1.0 (keep) item"
    assert aspect == 2.0, "duplicate is snapped to the borrow rung's aspect"
    assert any("copies from neighbors" in line for line in plan.actions)


def test_plan_borrow_copy_does_not_deplete_small_donor():
    # donor rung has exactly one batch; move could not borrow, but copy can
    # (it never removes the donor's originals).
    aspects = [1.0] * 4 + [2.0] * 2  # rung0 keep x4, rung1 borrow-copy x2
    rungs = [1.0, 2.0]
    tiers = [BucketTier(max_size=4, strategy=BORROW, mode=BORROW_COPY)]  # rung0 (4) is KEEP
    plan = plan_rebalance(aspects, rungs, tiers, batch_size=4)

    # borrow rung needs 2 more to reach a batch of 4; both come as copies
    assert len(plan.copies) == 2
    assert all(donor < 4 and aspect == 2.0 for donor, aspect in plan.copies)
    # donor untouched: still all kept, no overrides
    assert all(plan.keep)
    assert plan.override_aspect == [None] * 6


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
    # 3 -> next multiple of 4 is 4; repeats sum to the target
    assert sum(plan.repeat) == 4
    # distribution is as even as possible (one item repeated twice)
    assert sorted(plan.repeat) == [1, 1, 2]
    assert all(plan.keep)


def test_plan_repeat_large_fill_distributes_evenly():
    aspects = [1.0] * 3
    tiers = [BucketTier(max_size=10, strategy=REPEAT)]
    plan = plan_rebalance(aspects, [1.0], tiers, batch_size=8)
    assert sum(plan.repeat) == 8  # 3 -> 8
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

    # populations snapshot is pre-rebalance
    assert plan.populations == {0: 1, 1: 20, 2: 4, 3: 7}

    # drop: the single 0.5 item (index 0)
    assert plan.keep[0] is False
    assert all(plan.keep[1:])

    # donate: the four 1.5 items snap to 1.0 (closer of the two surviving rungs)
    donate_idxs = list(range(21, 25))
    for i in donate_idxs:
        assert plan.override_aspect[i] == 1.0

    # borrow: exactly one rung1-native item moves to 2.0 to lift 7 -> 8
    borrowed = [i for i, ov in enumerate(plan.override_aspect) if ov == 2.0]
    assert len(borrowed) == 1
    assert 1 <= borrowed[0] <= 20, "borrowed item must be a native 1.0 (donor) item"

    # donated items are not also borrowed (override already set)
    assert all(plan.override_aspect[i] == 1.0 for i in donate_idxs)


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
    # sorted by aspect -> 0.5 rung first
    assert "1:2.00" in lines[0]
    assert "2.00:1" in lines[1]
    assert "#" in out


def test_format_histogram_empty():
    assert "no populated buckets" in format_histogram({}, [])


# --------------------------------------------------------------------------- #
# max_resolution cap (clamp extreme aspect rungs to a model's positional range)
# --------------------------------------------------------------------------- #

def test_clamp_resolution_within_cap_is_identity():
    res = (1024.0, 1536.0)
    assert clamp_resolution_to_max(res, 2048) is res


def test_clamp_resolution_scales_down_preserving_aspect():
    # 2176-wide bucket (the Cosmos/Anima crash case) capped at 2048
    h, w = clamp_resolution_to_max((1088.0, 2176.0), 2048)
    assert max(h, w) == 2048
    assert abs((w / h) - 2.0) < 1e-9  # aspect preserved


def test_build_bucket_resolutions_caps_long_edge():
    # Without a cap the 1536 budget produces buckets whose long edge exceeds 2048;
    # with the cap none may (this is exactly what overran the Cosmos RoPE table).
    uncapped, _ = build_bucket_resolutions([1536], quantization=64, aspect_tolerance=0.0)
    assert any(max(r) > 2048 for r in uncapped[1536])

    capped, _ = build_bucket_resolutions([1536], quantization=64, aspect_tolerance=0.0, max_resolution=2048)
    assert all(max(r) <= 2048 for r in capped[1536])
    # cap is a multiple of quantization, so capped edges land exactly on it
    assert max(max(r) for r in capped[1536]) == 2048
    # every dim stays quantization-aligned (latent-patch safe)
    assert all(h % 64 == 0 and w % 64 == 0 for h, w in capped[1536])


def test_build_bucket_resolutions_uncapped_unchanged():
    # Default (no cap) must reproduce prior behavior bit-for-bit.
    a, _ = build_bucket_resolutions([1024], quantization=64, aspect_tolerance=0.0)
    b, _ = build_bucket_resolutions([1024], quantization=64, aspect_tolerance=0.0, max_resolution=None)
    assert sorted(a[1024]) == sorted(b[1024])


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
    # budget None ("take all whole batches") == upstream drop-last: a 10-image
    # bucket yields two whole batches (8), the remainder of 2 is dropped.
    pops = {"g": {"sq": 10}}
    sel = plan_bucket_sample_selection(pops, {"g": None}, BATCH)
    assert sel["g"]["sq"] == 8
    assert realized_bucket_batches(sel, BATCH) == {"sq": 2}


def test_select_excludes_sub_batch_bucket():
    # a bucket below batch_size can never form a batch -> excluded entirely,
    # never partially selected ("stop picking buckets that can't fill a batch").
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
    assert sel["g"]["sq"] == 8  # round(10/4)=2 banker's -> 2 batches
    # and never exceeds availability / its budget neighborhood
    assert sel["g"]["sq"] <= 100


def test_select_every_bucket_total_is_batch_multiple():
    # mixed populations, SAMPLES budget spread across buckets: every emitted
    # bucket is a whole number of batches.
    pops = {"g": {"sq": 40, "tall": 24, "wide": 16}}
    sel = plan_bucket_sample_selection(pops, {"g": 20}, BATCH)
    for bucket, total in _per_bucket_totals(sel).items():
        assert total % BATCH == 0, (bucket, total)


def test_select_preserves_cross_concept_mixing():
    # two concepts share the "sq" bucket; the per-bucket global count must be a
    # whole-batch multiple AND both concepts contribute (mixing preserved, not
    # forced concept-homogeneous).
    pops = {"a": {"sq": 10}, "b": {"sq": 10}}
    sel = plan_bucket_sample_selection(pops, {"a": None, "b": None}, BATCH)
    total = sel["a"]["sq"] + sel["b"]["sq"]
    assert total % BATCH == 0
    assert total == 20  # 20 // 4 = 5 whole batches, nothing dropped
    assert sel["a"]["sq"] > 0 and sel["b"]["sq"] > 0


def test_select_cross_concept_rescues_shared_bucket():
    # neither concept alone fills a batch in "wide" (2 + 2), but pooled they make
    # one whole batch -> the shared bucket is selected (mixing is what saves it).
    pops = {"a": {"wide": 2}, "b": {"wide": 2}}
    sel = plan_bucket_sample_selection(pops, {"a": None, "b": None}, BATCH)
    assert sel["a"]["wide"] + sel["b"]["wide"] == BATCH


def test_select_caps_at_availability():
    # a generous budget can't draw more than a bucket holds (floored to batches).
    pops = {"g": {"sq": 9}}
    sel = plan_bucket_sample_selection(pops, {"g": 1000}, BATCH)
    assert sel["g"]["sq"] == 8  # floor(9/4)*4


def test_realized_bucket_batches_sums_steps_per_epoch():
    pops = {"g": {"sq": 40, "tall": 24}}
    sel = plan_bucket_sample_selection(pops, {"g": None}, BATCH)
    batches = realized_bucket_batches(sel, BATCH)
    assert batches == {"sq": 10, "tall": 6}
    assert sum(batches.values()) == 16  # steps_per_epoch (micro-batches)


# --------------------------------------------------------------------------- #
# manual runner (no pytest required)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import traceback

    tests = sorted(
        (name, obj)
        for name, obj in dict(globals()).items()
        if name.startswith("test_") and callable(obj)
    )
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:  # noqa: BLE001 -- test harness reports all failures
            failures += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
