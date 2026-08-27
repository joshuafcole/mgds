"""End-to-end tests driving the real pipeline modules with stubbed I/O.

Unlike test_bucket_rebalancing.py (which tests the pure planner), these exercise
the actual ``AspectBucketing``, ``AspectBatchSorting`` and
``InlineAspectBatchSorting`` classes through their real ``start`` / ``get_item``
code paths -- counting, planning, rung override, tag emission, and the sorter's
drop/repeat handling -- without images, VAE or CUDA. Pipeline I/O is faked by
overriding the three base accessors.
"""

import contextlib
import io
import os
import tempfile
from collections import Counter
from random import Random

from PIL import Image

from mgds.pipelineModules.AspectBatchSorting import AspectBatchSorting
from mgds.pipelineModules.AspectBucketing import AspectBucketing
from mgds.pipelineModules.AspectBucketRebalance import AspectBucketRebalance
from mgds.pipelineModules.InlineAspectBatchSorting import InlineAspectBatchSorting
from mgds.pipelineModules.VariationSorting import VariationSorting
from mgds.util.bucketRebalancing import BORROW, BORROW_COPY, BucketTier

QUANT = 64
BATCH = 4


def _store(resolutions, budget="512"):
    """Build a fake previous-module store: one value per item, per input name."""
    n = len(resolutions)
    return {
        "original_resolution": list(resolutions),
        "settings.target_resolution": [budget] * n,
        "settings.target_frames": ["1"] * n,
        "concept.enable_override": [False] * n,
        # start() parses every override value to collect possible resolutions even
        # when disabled, so use a valid (no-op) budget rather than an empty string.
        "concept.resolution_override": [budget] * n,
    }


def _patch_io(module, store):
    module._store = store

    def get_previous_length(name):
        return len(store[name])

    def get_previous_item(variation, name, index):
        return store[name][index]

    def get_rand(variation, index=-1):
        return Random(hash((variation, index)))

    module._get_previous_length = get_previous_length
    module._get_previous_item = get_previous_item
    module._get_rand = get_rand


def _make_bucketing(store, tiers):
    module = AspectBucketing(
        quantization=QUANT,
        resolution_in_name="original_resolution",
        target_resolution_in_name="settings.target_resolution",
        enable_target_resolutions_override_in_name="concept.enable_override",
        target_resolutions_override_in_name="concept.resolution_override",
        target_frames_in_name="settings.target_frames",
        frame_dim_enabled=False,
        scale_resolution_out_name="scale_resolution",
        crop_resolution_out_name="crop_resolution",
        possible_resolutions_out_name="possible_resolutions",
        bucket_aspect_tolerance=0.0,
        batch_size=BATCH,
        min_bucket_tiers=tiers,
        keep_out_name="bucket_keep",
        repeat_out_name="bucket_repeat",
    )
    _patch_io(module, store)
    return module


def _run_bucketing(store, tiers, capture=False):
    """start() + get_item() for every item. Returns the module, per-item dicts, stdout."""
    module = _make_bucketing(store, tiers)
    buf = io.StringIO()
    ctx = contextlib.redirect_stdout(buf) if capture else contextlib.nullcontext()
    with ctx:
        module.start(0)
    items = [module.get_item(0, i) for i in range(len(store["original_resolution"]))]
    return module, items, buf.getvalue()


def _run_sorter_random_access(items, tiers_present=True, groups=None, budgets=None, variation=0):
    """Drive AspectBatchSorting over the AspectBucketing outputs; return index_list.

    ``groups`` (per-item group id) + ``budgets`` (per-item sample budget, <0 =
    take-all) opt the sorter into bucket-aware whole-batch selection."""
    sorter_store = {
        "crop_resolution": [it["crop_resolution"] for it in items],
        "bucket_keep": [it["bucket_keep"] for it in items],
        "bucket_repeat": [it["bucket_repeat"] for it in items],
    }
    if groups is not None:
        sorter_store["bucket_group"] = list(groups)
    if budgets is not None:
        sorter_store["bucket_budget"] = list(budgets)
    sorter = AspectBatchSorting(
        resolution_in_name="crop_resolution",
        names=[],
        batch_size=BATCH,
        keep_in_name="bucket_keep" if tiers_present else None,
        repeat_in_name="bucket_repeat" if tiers_present else None,
        group_in_name="bucket_group" if groups is not None else None,
        budget_in_name="bucket_budget" if budgets is not None else None,
    )
    _patch_io(sorter, sorter_store)
    sorter.current_variation = variation
    sorter.start(variation)
    return sorter.index_list


def _run_sorter_inline(items, groups=None, budgets=None, variation=0):
    """Drive InlineAspectBatchSorting; return the flat list of emitted in-indices."""
    n = len(items)
    sorter_store = {
        "crop_resolution": [it["crop_resolution"] for it in items],
        "bucket_keep": [it["bucket_keep"] for it in items],
        "bucket_repeat": [it["bucket_repeat"] for it in items],
        # a data field so get_next_item has something to carry + a stable identity
        "idx": list(range(n)),
    }
    if groups is not None:
        sorter_store["bucket_group"] = list(groups)
    if budgets is not None:
        sorter_store["bucket_budget"] = list(budgets)
    sorter = InlineAspectBatchSorting(
        resolution_in_name="crop_resolution",
        names=["idx"],
        batch_size=BATCH,
        keep_in_name="bucket_keep",
        repeat_in_name="bucket_repeat",
        group_in_name="bucket_group" if groups is not None else None,
        budget_in_name="bucket_budget" if budgets is not None else None,
    )
    _patch_io(sorter, sorter_store)
    sorter.current_variation = variation
    sorter.start(variation, 0)
    emitted = []
    while sorter.has_next():
        emitted.append(sorter.get_next_item()["idx"])
    return emitted


# --------------------------------------------------------------------------- #
# Scenario: 8 square (keep) + 3 tall (repeat) + 1 wide (drop)
# --------------------------------------------------------------------------- #

def _drop_repeat_scenario():
    resolutions = (
        [(512, 512)] * 8       # idx 0..7   aspect 1.0  -> keep (8 >= all tiers)
        + [(512, 256)] * 3     # idx 8..10  aspect 2.0  -> repeat (<6)
        + [(256, 512)] * 1     # idx 11     aspect 0.5  -> drop (<2)
    )
    tiers = [
        BucketTier(max_size=2, strategy="drop"),
        BucketTier(max_size=6, strategy="repeat"),
    ]
    return resolutions, tiers


def test_e2e_bucketing_emits_drop_and_repeat_tags():
    resolutions, tiers = _drop_repeat_scenario()
    _, items, out = _run_bucketing(_store(resolutions), tiers, capture=True)

    keep = [it["bucket_keep"] for it in items]
    repeat = [it["bucket_repeat"] for it in items]

    # the single wide image (idx 11) is dropped; everything else kept
    assert keep[11] is False
    assert all(keep[i] for i in range(11))

    # the 3 tall images (idx 8..10) are repeated up to the next batch multiple (4)
    assert sum(repeat[8:11]) == 4
    assert sorted(repeat[8:11]) == [1, 1, 2]
    # square + wide images are not repeated
    assert repeat[0:8] == [1] * 8 and repeat[11] == 1

    # the histogram + action log printed
    assert "aspect-rung populations" in out
    assert "drop" in out and "repeat" in out


def test_e2e_drop_repeat_through_random_access_sorter():
    resolutions, tiers = _drop_repeat_scenario()
    _, items, _ = _run_bucketing(_store(resolutions), tiers)
    index_list = _run_sorter_random_access(items)

    counts = Counter(index_list)
    # the dropped wide image never appears
    assert 11 not in counts
    # each square image appears exactly once (8 -> two full batches)
    for i in range(8):
        assert counts[i] == 1
    # the tall trio appears with total multiplicity 4 (one full batch)
    assert sum(counts[i] for i in (8, 9, 10)) == 4
    # everything the sorter emits is batch-aligned: 8 square + 4 tall = 12
    assert len(index_list) == 12
    assert len(index_list) % BATCH == 0


def test_e2e_drop_repeat_through_inline_sorter():
    resolutions, tiers = _drop_repeat_scenario()
    _, items, _ = _run_bucketing(_store(resolutions), tiers)
    emitted = _run_sorter_inline(items)

    counts = Counter(emitted)
    assert 11 not in counts                         # dropped
    assert all(counts[i] == 1 for i in range(8))    # square kept once each
    assert sum(counts[i] for i in (8, 9, 10)) == 4  # tall repeated to a batch
    assert len(emitted) == 12 and len(emitted) % BATCH == 0


def test_e2e_disabled_tags_reproduce_prior_drop_last():
    # No tiers: the lone wide image forms a sub-batch bucket and the sorter's
    # drop-last discards it, exactly as before (the keep tag is all-True).
    resolutions = [(512, 512)] * 8 + [(256, 512)] * 1
    _, items, _ = _run_bucketing(_store(resolutions), tiers=[])
    assert all(it["bucket_keep"] for it in items)
    assert all(it["bucket_repeat"] == 1 for it in items)

    index_list = _run_sorter_random_access(items, tiers_present=False)
    counts = Counter(index_list)
    assert 8 not in counts            # the wide singleton is dropped by drop-last
    assert len(index_list) == 8       # only the square batches survive


def test_e2e_no_tags_wired_leaves_outputs_untouched():
    """The knob is opt-in end to end: with no out names wired the module emits
    exactly the two resolutions it always did, and nothing else."""
    resolutions, tiers = _drop_repeat_scenario()
    module = AspectBucketing(
        quantization=QUANT,
        resolution_in_name="original_resolution",
        target_resolution_in_name="settings.target_resolution",
        enable_target_resolutions_override_in_name="concept.enable_override",
        target_resolutions_override_in_name="concept.resolution_override",
        target_frames_in_name="settings.target_frames",
        frame_dim_enabled=False,
        scale_resolution_out_name="scale_resolution",
        crop_resolution_out_name="crop_resolution",
        possible_resolutions_out_name="possible_resolutions",
    )
    _patch_io(module, _store(resolutions))
    module.start(0)
    item = module.get_item(0, 0)
    assert set(item) == {"scale_resolution", "crop_resolution"}
    assert len(module.get_outputs()) == 3, "no keep/repeat outputs are advertised"


# --------------------------------------------------------------------------- #
# Scenario: donate remaps a sparse rung onto its nearest surviving neighbour
# --------------------------------------------------------------------------- #

def test_e2e_donate_remaps_crop_resolution():
    resolutions = (
        [(512, 512)] * 8       # idx 0..7  square -> keep
        + [(512, 256)] * 4     # idx 8..11 tall  -> donate (<6) to nearest survivor
    )
    tiers = [BucketTier(max_size=6, strategy="donate")]
    _, items, _ = _run_bucketing(_store(resolutions), tiers)

    square_crop = items[0]["crop_resolution"]

    # donated tall items now carry the square bucket's crop resolution
    assert all(items[i]["crop_resolution"] == square_crop for i in range(8, 12))
    # nobody dropped or repeated; donate is a pure resolution remap
    assert all(it["bucket_keep"] for it in items)
    assert all(it["bucket_repeat"] == 1 for it in items)

    # through the sorter: one bucket of 12 -> three full batches, none dropped
    index_list = _run_sorter_random_access(items)
    assert len(index_list) == 12
    assert len(set(index_list)) == 12  # each item once (no repeats)
    assert len({items[i]["crop_resolution"] for i in index_list}) == 1


def test_e2e_donate_actually_moves_the_crop():
    """The donate test above compares against the *post*-donate crop, so it would
    still pass if donate were a no-op and both rungs happened to share a bucket.
    Pin that the tall rung's own bucket is a different resolution."""
    resolutions = [(512, 512)] * 8 + [(512, 256)] * 4
    _, untouched, _ = _run_bucketing(_store(resolutions), tiers=[])
    assert untouched[8]["crop_resolution"] != untouched[0]["crop_resolution"], \
        "without donate the two rungs must land in different buckets"

    _, donated, _ = _run_bucketing(_store(resolutions), [BucketTier(max_size=6, strategy="donate")])
    assert donated[8]["crop_resolution"] == donated[0]["crop_resolution"]


# --------------------------------------------------------------------------- #
# Scenario: borrow-copy mints real re-cropped duplicate rows that fill the
# borrow bucket, driving the full AspectBucketRebalance -> AspectBucketing
# (consumer mode) -> sorter chain over actual image files.
# --------------------------------------------------------------------------- #

def _write_image(path, height, width):
    Image.new("RGB", (width, height)).save(path)  # PIL size is (width, height)


def _make_rebalance(store, tiers):
    module = AspectBucketRebalance(
        path_in_name="image_path",
        concept_in_name="concept",
        target_resolution_in_name="settings.target_resolution",
        enable_target_resolutions_override_in_name="concept.enable_override",
        target_resolutions_override_in_name="concept.resolution_override",
        quantization=QUANT,
        bucket_aspect_tolerance=0.0,
        batch_size=BATCH,
        min_bucket_tiers=tiers,
        image_extensions={".png"},
        path_out_name="image_path",
        concept_out_name="concept",
        keep_out_name="bucket_keep",
        repeat_out_name="bucket_repeat",
        override_rung_out_name="bucket_override_rung",
    )
    _patch_io(module, store)
    return module


def _consumer_bucketing(store):
    module = AspectBucketing(
        quantization=QUANT,
        resolution_in_name="original_resolution",
        target_resolution_in_name="settings.target_resolution",
        enable_target_resolutions_override_in_name="concept.enable_override",
        target_resolutions_override_in_name="concept.resolution_override",
        target_frames_in_name="settings.target_frames",
        frame_dim_enabled=False,
        scale_resolution_out_name="scale_resolution",
        crop_resolution_out_name="crop_resolution",
        possible_resolutions_out_name="possible_resolutions",
        bucket_aspect_tolerance=0.0,
        batch_size=BATCH,
        min_bucket_tiers=[],  # consumer mode: no self-planning
        override_rung_in_name="bucket_override_rung",
    )
    _patch_io(module, store)
    return module


def test_e2e_borrow_copy_mints_duplicate_rows_through_full_chain():
    # 8 square (keep) + 2 tall (borrow-copy). Tall needs 2 more to reach a batch
    # of 4, so 2 re-cropped duplicate rows are minted from square donors.
    src_res = [(64, 64)] * 8 + [(64, 32)] * 2  # (h, w): square aspect 1.0, tall 2.0
    tiers = [BucketTier(max_size=6, strategy=BORROW, mode=BORROW_COPY)]

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, (h, w) in enumerate(src_res):
            path = os.path.join(tmp, f"img_{i}.png")
            _write_image(path, h, w)
            paths.append(path)

        n = len(paths)
        rebalance_store = {
            "image_path": paths,
            "concept": [{"path": tmp}] * n,
            "settings.target_resolution": ["512"] * n,
            "concept.enable_override": [False] * n,
            "concept.resolution_override": ["512"] * n,
        }
        rebal = _make_rebalance(rebalance_store, tiers)
        rebal.start(0)

        # two duplicate rows appended (10 originals -> 12 rows), both re-using a
        # square donor's image path but tagged with the tall rung.
        assert rebal.length() == n + 2
        rows = [rebal.get_item(0, i) for i in range(rebal.length())]
        assert all(r["bucket_keep"] for r in rows)             # copy drops nobody
        assert all(r["bucket_repeat"] == 1 for r in rows)      # copy repeats nobody
        copy_rows = rows[n:]
        assert all(r["image_path"] in paths[:8] for r in copy_rows)  # donors are squares
        assert all(r["bucket_override_rung"] is not None for r in copy_rows)
        # originals untouched
        assert all(rows[i]["bucket_override_rung"] is None for i in range(n))

    # feed the (expanded) rows into AspectBucketing in consumer mode
    src_index = [paths.index(r["image_path"]) for r in rows]
    consumer_store = {
        "original_resolution": [src_res[s] for s in src_index],
        "settings.target_resolution": ["512"] * len(rows),
        "settings.target_frames": ["1"] * len(rows),
        "concept.enable_override": [False] * len(rows),
        "concept.resolution_override": ["512"] * len(rows),
        "bucket_override_rung": [r["bucket_override_rung"] for r in rows],
    }
    bucketing = _consumer_bucketing(consumer_store)
    bucketing.start(0)
    crops = [bucketing.get_item(0, i)["crop_resolution"] for i in range(len(rows))]

    # the two copy rows land in the SAME crop bucket as the native tall images
    tall_crop = crops[8]
    assert crops[9] == tall_crop
    assert crops[10] == tall_crop and crops[11] == tall_crop
    # square donors still occupy their own (different) bucket -- not depleted
    assert crops[0] != tall_crop
    assert sum(1 for c in crops if c == tall_crop) == 4  # 2 native + 2 copies = one batch

    # through the sorter: the tall bucket now forms a full batch; nothing dropped
    sorter_store = {
        "crop_resolution": crops,
        "bucket_keep": [r["bucket_keep"] for r in rows],
        "bucket_repeat": [r["bucket_repeat"] for r in rows],
    }
    sorter = AspectBatchSorting(
        resolution_in_name="crop_resolution", names=[], batch_size=BATCH,
        keep_in_name="bucket_keep", repeat_in_name="bucket_repeat",
    )
    _patch_io(sorter, sorter_store)
    sorter.current_variation = 0
    sorter.start(0)
    index_list = sorter.index_list
    assert len(index_list) == 12 and len(index_list) % BATCH == 0  # 8 square + 4 tall
    tall_indices = [i for i, c in enumerate(crops) if c == tall_crop]
    assert sum(1 for i in index_list if i in tall_indices) == 4    # tall batch survives


def test_e2e_borrow_copy_without_the_planner_leaves_the_bucket_short():
    """The control for the test above: with no tiers no rows are minted, and the
    tall bucket holds 2 -- below batch_size -- so drop-last discards it."""
    src_res = [(64, 64)] * 8 + [(64, 32)] * 2

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, (h, w) in enumerate(src_res):
            path = os.path.join(tmp, f"img_{i}.png")
            _write_image(path, h, w)
            paths.append(path)
        n = len(paths)
        rebal = _make_rebalance({
            "image_path": paths,
            "concept": [{"path": tmp}] * n,
            "settings.target_resolution": ["512"] * n,
            "concept.enable_override": [False] * n,
            "concept.resolution_override": ["512"] * n,
        }, tiers=[])
        rebal.start(0)
        assert rebal.length() == n, "no tiers must mint no rows"

    _, items, _ = _run_bucketing(_store(src_res), tiers=[])
    index_list = _run_sorter_random_access(items, tiers_present=False)
    assert len(index_list) == 8, "the 2-image tall bucket is dropped whole"


def test_e2e_rebalance_skips_non_image_and_unreadable_rows():
    """A video or a corrupt file has no readable header aspect; it must pass
    through untouched rather than being classified into some rung."""
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "good.png")
        _write_image(good, 64, 64)
        video = os.path.join(tmp, "clip.mp4")
        open(video, "wb").close()
        corrupt = os.path.join(tmp, "corrupt.png")
        with open(corrupt, "wb") as handle:
            handle.write(b"not a png")

        paths = [good, video, corrupt]
        rebal = _make_rebalance({
            "image_path": paths,
            "concept": [{"path": tmp}] * 3,
            "settings.target_resolution": ["512"] * 3,
            "concept.enable_override": [False] * 3,
            "concept.resolution_override": ["512"] * 3,
        }, tiers=[BucketTier(max_size=6, strategy="drop")])
        rebal.start(0)
        rows = [rebal.get_item(0, i) for i in range(rebal.length())]

    assert rebal.length() == 3, "no rows added or removed"
    # the video and the corrupt file are never classified, so never dropped
    assert rows[1]["bucket_keep"] is True and rows[1]["bucket_override_rung"] is None
    assert rows[2]["bucket_keep"] is True and rows[2]["bucket_override_rung"] is None
    # the readable image was classified, and its lone rung is below the tier
    assert rows[0]["bucket_keep"] is False


# --------------------------------------------------------------------------- #
# Scenario: bucket-aware whole-batch SAMPLES selection. A single concept
# (group 0) with a SAMPLES budget drawn across two well-filled buckets plus one
# sub-batch bucket. The sorter must emit only whole batches, never touch the
# sub-batch bucket, and emit a *stable count* every epoch.
# --------------------------------------------------------------------------- #

def _samples_scenario():
    # 20 square + 12 tall (both fill many batches) + 2 wide (sub-batch, must be
    # excluded, never padded). One group, SAMPLES budget 16.
    resolutions = [(512, 512)] * 20 + [(512, 256)] * 12 + [(256, 512)] * 2
    n = len(resolutions)
    groups = [0] * n
    budgets = [16] * n  # SAMPLES target for the (single) group
    return resolutions, groups, budgets


def test_e2e_samples_selection_whole_batches_only_random_access():
    resolutions, groups, budgets = _samples_scenario()
    _, items, _ = _run_bucketing(_store(resolutions), tiers=[])
    index_list = _run_sorter_random_access(items, tiers_present=False, groups=groups, budgets=budgets)

    by_bucket = Counter(items[i]["crop_resolution"] for i in index_list)
    # every emitted bucket is a whole number of batches
    assert all(count % BATCH == 0 for count in by_bucket.values())
    # the 2 wide images form a sub-batch bucket -> never selected, never padded
    wide_crop = items[32]["crop_resolution"]
    assert by_bucket.get(wide_crop, 0) == 0
    assert 32 not in index_list and 33 not in index_list
    # the budget is shared between the two viable buckets in proportion to their
    # populations (20 square : 12 tall of a 16 budget -> 2 batches : 1 batch),
    # not split evenly between them
    assert len(index_list) % BATCH == 0
    square_crop, tall_crop = items[0]["crop_resolution"], items[20]["crop_resolution"]
    assert by_bucket[square_crop] == 8
    assert by_bucket[tall_crop] == 4
    assert len(index_list) == 12


def test_e2e_samples_selection_stable_count_across_epochs():
    # The failure mode the old runtime pad papered over: the per-epoch batch count
    # must not wobble.
    resolutions, groups, budgets = _samples_scenario()
    _, items, _ = _run_bucketing(_store(resolutions), tiers=[])

    runs = [
        _run_sorter_random_access(items, tiers_present=False, groups=groups, budgets=budgets, variation=v)
        for v in range(4)
    ]
    lengths = {len(r) for r in runs}
    assert len(lengths) == 1, f"batch count wobbled across epochs: {lengths}"
    # per-bucket batch counts are stable too, even though membership rotates
    per_bucket = [Counter(items[i]["crop_resolution"] for i in r) for r in runs]
    assert all(pb == per_bucket[0] for pb in per_bucket)
    # membership actually rotates (not the identical selection every epoch)
    assert len({tuple(sorted(r)) for r in runs}) > 1


def test_e2e_samples_selection_whole_batches_only_inline():
    resolutions, groups, budgets = _samples_scenario()
    _, items, _ = _run_bucketing(_store(resolutions), tiers=[])
    emitted = _run_sorter_inline(items, groups=groups, budgets=budgets)

    by_bucket = Counter(items[i]["crop_resolution"] for i in emitted)
    assert all(count % BATCH == 0 for count in by_bucket.values())
    wide_crop = items[32]["crop_resolution"]
    assert by_bucket.get(wide_crop, 0) == 0
    assert len(emitted) % BATCH == 0


def test_e2e_take_all_budget_matches_drop_last():
    # budget < 0 ("take all whole batches") reproduces plain drop-last: the lone
    # wide singleton is dropped, the 8 square images form two batches.
    resolutions = [(512, 512)] * 8 + [(256, 512)] * 1
    _, items, _ = _run_bucketing(_store(resolutions), tiers=[])
    n = len(resolutions)
    index_list = _run_sorter_random_access(
        items, tiers_present=False, groups=[0] * n, budgets=[-1] * n
    )
    counts = Counter(index_list)
    assert 8 not in counts            # sub-batch singleton excluded
    assert len(index_list) == 8


# --------------------------------------------------------------------------- #
# VariationSorting emits the group id + budget the sorter consumes, and passes a
# SAMPLES group's FULL population downstream (the sorter does the draw).
# --------------------------------------------------------------------------- #

def _variation_store(n, balancing, strategy, path="/a"):
    return {
        "idx": list(range(n)),
        "concept.balancing": [balancing] * n,
        "concept.balancing_strategy": [strategy] * n,
        "concept.path": [path] * n,
        "concept.enabled": [True] * n,
    }


def _make_variation_sorting(store):
    variation_sorting = VariationSorting(
        names=["idx"],
        balancing_in_name="concept.balancing",
        balancing_strategy_in_name="concept.balancing_strategy",
        variations_group_in_name=["concept.path"],
        group_enabled_in_name="concept.enabled",
        group_out_name="bucket_group",
        budget_out_name="bucket_budget",
    )
    _patch_io(variation_sorting, store)
    variation_sorting.current_variation = 0
    variation_sorting.start(0)
    return variation_sorting


def test_e2e_variation_sorting_samples_emits_full_population_and_budget():
    n = 10
    sorting = _make_variation_sorting(_variation_store(n, 4.0, "SAMPLES"))
    # SAMPLES no longer subsets here -- the full population flows to the sorter
    assert sorting.length() == n
    groups = [sorting.get_item(0, i, "bucket_group")["bucket_group"] for i in range(n)]
    budgets = [sorting.get_item(0, i, "bucket_budget")["bucket_budget"] for i in range(n)]
    assert set(groups) == {0}    # single concept -> group id 0
    assert set(budgets) == {4}   # the SAMPLES target, emitted as the budget tag
    # carried names still pass through untouched
    assert sorted(sorting.get_item(0, i, "idx")["idx"] for i in range(n)) == list(range(n))


def test_e2e_variation_sorting_repeats_budget_is_take_all():
    n = 5
    sorting = _make_variation_sorting(_variation_store(n, 2.0, "REPEATS"))
    assert sorting.length() == 10  # REPEATS still materializes floor(n * balancing)
    budgets = {
        sorting.get_item(0, i, "bucket_budget")["bucket_budget"]
        for i in range(sorting.length())
    }
    assert budgets == {-1}         # take-all sentinel -> the sorter drop-lasts


def test_e2e_variation_sorting_distinct_groups_get_distinct_ids():
    store = {
        "idx": list(range(6)),
        "concept.balancing": [3.0] * 6,
        "concept.balancing_strategy": ["SAMPLES"] * 6,
        "concept.path": ["/a", "/a", "/a", "/b", "/b", "/b"],
        "concept.enabled": [True] * 6,
    }
    sorting = _make_variation_sorting(store)
    groups = {
        sorting.get_item(0, i, "bucket_group")["bucket_group"]
        for i in range(sorting.length())
    }
    assert groups == {0, 1}  # two concepts -> two stable group ids


def test_e2e_variation_sorting_without_tags_is_unchanged():
    """The emitter is opt-in: with no out names the module advertises and emits
    exactly what it did before."""
    n = 10
    sorting = VariationSorting(
        names=["idx"],
        balancing_in_name="concept.balancing",
        balancing_strategy_in_name="concept.balancing_strategy",
        variations_group_in_name=["concept.path"],
        group_enabled_in_name="concept.enabled",
    )
    _patch_io(sorting, _variation_store(n, 2.0, "REPEATS"))
    sorting.current_variation = 0
    sorting.start(0)
    assert sorting.get_outputs() == ["idx"]
    assert sorting.length() == 20  # floor(10 * 2.0)


# --------------------------------------------------------------------------- #
# resolution_mode: "split" (default, unchanged) vs opt-in "rotate"
# --------------------------------------------------------------------------- #

def _multi_budget_bucketing(resolutions, mode):
    module = AspectBucketing(
        quantization=QUANT,
        resolution_in_name="original_resolution",
        target_resolution_in_name="settings.target_resolution",
        enable_target_resolutions_override_in_name="concept.enable_override",
        target_resolutions_override_in_name="concept.resolution_override",
        target_frames_in_name="settings.target_frames",
        frame_dim_enabled=False,
        scale_resolution_out_name="scale_resolution",
        crop_resolution_out_name="crop_resolution",
        possible_resolutions_out_name="possible_resolutions",
        bucket_aspect_tolerance=0.0,
        resolution_mode=mode,
    )
    _patch_io(module, _store(resolutions, budget="512,960"))
    module.start(0)
    return module


def _budget_of(crop):
    """Recover which pixel budget a crop came from: budget == sqrt(h * w), rounded
    to whichever of the two configured budgets is nearer."""
    area = (crop[-2] * crop[-1]) ** 0.5
    return min((512, 960), key=lambda budget: abs(budget - area))


def test_e2e_rotate_trains_a_whole_epoch_at_one_budget():
    # A spread of aspects, so "split" really does scatter them across budgets.
    resolutions = ([(512, 512)] * 6 + [(512, 256)] * 6 + [(256, 512)] * 6)

    split = _multi_budget_bucketing(resolutions, "split")
    split_budgets = {
        _budget_of(split.get_item(0, i)["crop_resolution"]) for i in range(len(resolutions))
    }
    assert len(split_budgets) == 2, "the control: split must scatter the epoch across budgets"

    rotate = _multi_budget_bucketing(resolutions, "rotate")
    rotate_budgets = {
        _budget_of(rotate.get_item(0, i)["crop_resolution"]) for i in range(len(resolutions))
    }
    assert len(rotate_budgets) == 1, "rotate must train the whole epoch at one budget"


def test_e2e_rotate_rotates_the_budget_across_epochs():
    """One budget per epoch, but not the same one forever -- otherwise the run
    would only ever see a single resolution."""
    resolutions = [(512, 512)] * 4 + [(512, 256)] * 4
    module = _multi_budget_bucketing(resolutions, "rotate")
    seen = set()
    for variation in range(8):
        module.start(variation)
        epoch = {
            _budget_of(module.get_item(variation, i)["crop_resolution"])
            for i in range(len(resolutions))
        }
        # sampling one item per epoch would pass under "split" too, since split
        # also varies the budget with the variation -- so check the whole epoch
        assert len(epoch) == 1, f"epoch {variation} used more than one budget: {epoch}"
        seen |= epoch
    assert seen == {512, 960}, f"the budget did not rotate across epochs: {seen}"


def test_e2e_split_is_the_default_and_is_unchanged():
    resolutions = [(512, 512)] * 4 + [(512, 256)] * 4
    default = _multi_budget_bucketing(resolutions, "split")
    assert default.resolution_mode == "split"
    explicit = AspectBucketing(
        quantization=QUANT,
        resolution_in_name="original_resolution",
        target_resolution_in_name="settings.target_resolution",
        enable_target_resolutions_override_in_name="concept.enable_override",
        target_resolutions_override_in_name="concept.resolution_override",
        target_frames_in_name="settings.target_frames",
        frame_dim_enabled=False,
        scale_resolution_out_name="scale_resolution",
        crop_resolution_out_name="crop_resolution",
        possible_resolutions_out_name="possible_resolutions",
    )
    _patch_io(explicit, _store(resolutions, budget="512,960"))
    explicit.start(0)
    assert explicit.resolution_mode == "split"
    assert [default.get_item(0, i)["crop_resolution"] for i in range(len(resolutions))] == \
           [explicit.get_item(0, i)["crop_resolution"] for i in range(len(resolutions))]
