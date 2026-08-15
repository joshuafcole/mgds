"""Population-aware aspect-bucket rebalancing (pure, dependency-light core).

This module decides what to do with sparse aspect buckets *before* images are
cropped, so that buckets too small to form a training batch are not silently
dropped by the batch sorter's per-bucket drop-last.

It operates on aspect **rungs** -- indices into ``CANONICAL_RUNG_ASPECTS``, the
*unquantized* aspect ladder -- rather than per-budget pixel resolutions. A rung is
the unit of planning; each budget renders every rung to its own quantized crop.

That indirection is load-bearing, and it was learned the hard way. This module used
to plan against ``reference_rung_aspects`` -- the *largest* budget's quantized
ladder -- on the stated assumption that "rung membership is the same at every
budget". It is not. Quantizing to a fixed pixel step is a far larger *relative*
distortion at a small budget than at a large one, and ``collapse_close_aspects``
merges different neighbours at different budgets, so the two ladders draw their
basin boundaries in different places. With budgets ``[512, 960]`` at quantization
64, **9 of 11 rungs split across more than one bucket** at the smaller budget: a
rung the planner had just lifted to a full batch realized 6 of 8, fell back under
``batch_size``, and was dropped whole by ``plan_bucket_sample_selection`` -- 9 of 33
images trained on nothing while the log announced a healthy plan.

Routing by rung *index* rather than by aspect *float* is what makes the plan sound.
Every bucket at every budget is a union of whole rungs, so collapsing can only add
to a rung's population, never split it; the planner's guarantee ("this rung now
holds at least ``batch_size`` items") therefore survives into every budget.
Emitting an override as a float aspect and re-decoding it against a different
ladder was the round-trip that lost the information.

No torch/numpy import on purpose: the planning logic is plain Python so it can be
unit-tested in isolation. ``AspectBucketing`` consumes the plan and looks each rung
up in the chosen budget's rung table.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

# Strategy identifiers (what to do with a rung whose population is below a tier).
KEEP = "keep"
DROP = "drop"
DONATE = "donate"
BORROW = "borrow"
REPEAT = "repeat"

# Borrow sub-modes.
BORROW_MOVE = "move"  # donor gives the image up (it trains only at the borrower's aspect)
BORROW_COPY = "copy"  # donor keeps it too; a re-cropped duplicate also fills the borrower

_STRATEGIES = frozenset({KEEP, DROP, DONATE, BORROW, REPEAT})

# Canonical aspect ladder (height, width), expanded per pixel budget into a family
# of buckets. Shared by the planner (to derive rung aspects) and AspectBucketing
# (to build the concrete crop resolutions) so the two can never disagree on which
# rung an image lands in.
ASPECT_LADDER: list[tuple[float, float]] = [
    (1.0, 1.0),
    (1.0, 1.25),
    (1.0, 1.5),
    (1.0, 1.75),
    (1.0, 2.0),
    (1.0, 2.5),
    (1.0, 3.0),
    (1.0, 3.5),
    (1.0, 4.0),
]


def _canonical_rung_aspects() -> list[float]:
    """Both orientations of :data:`ASPECT_LADDER` as height/width, deduped and sorted.

    Sorted so a rung's neighbours in index order are its neighbours in aspect order;
    deduped because the square rung is its own inverse and would otherwise appear
    twice, giving one aspect two rung indices (``assign_nearest_rung`` would only
    ever return the first, leaving a rung nothing could land on natively).
    """
    both = {h / w for (h, w) in ASPECT_LADDER} | {w / h for (h, w) in ASPECT_LADDER}
    return sorted(both)


# THE rung vocabulary: unquantized, budget-free, so a rung index means the same thing
# everywhere. Plans are expressed in these indices; each budget renders them to
# concrete crops via ``build_bucket_resolutions``'s third return value.
CANONICAL_RUNG_ASPECTS: list[float] = _canonical_rung_aspects()


def rung_resolution(aspect: float, budget: int) -> tuple[float, float]:
    """The unquantized ``(height, width)`` that renders ``aspect`` at ``budget``.

    Solves ``h / w == aspect`` and ``h * w == budget ** 2`` -- i.e. the pixel count is
    the budget squared regardless of how extreme the aspect is, which is what makes
    the ladder a family of equal-cost crops.
    """
    root = math.sqrt(aspect)
    return (budget * root, budget / root)


@dataclass(frozen=True)
class BucketTier:
    """A single rule: rungs whose population is ``< max_size`` use ``strategy``.

    Tiers are evaluated smallest-``max_size``-first and the first match wins, so
    e.g. ``[(2, drop), (6, donate), (10, borrow)]`` means: 1 image -> drop,
    2-5 -> donate, 6-9 -> borrow, >=10 -> keep. ``mode`` applies only to BORROW.
    """

    max_size: int
    strategy: str
    mode: str = BORROW_MOVE

    def __post_init__(self) -> None:
        if self.strategy not in _STRATEGIES:
            raise ValueError(f"unknown bucket strategy: {self.strategy!r}")
        if self.max_size < 0:
            raise ValueError(f"tier max_size must be >= 0, got {self.max_size}")


@dataclass
class RebalancePlan:
    """Per-item decisions derived from the initial population snapshot.

    ``keep[i]``          -- ``False`` => drop item ``i`` before batching.
    ``override_rung[i]`` -- put item ``i`` in this rung instead of its native one
                            (``None`` => unchanged). Used by donate / borrow-move.
    ``repeat[i]``        -- emit item ``i`` this many times (``>= 1``). Used by repeat.
    ``copies``           -- ``(item, rung)`` pairs: emit an *extra* re-cropped
                            duplicate of ``item`` in ``rung``, leaving the original
                            untouched. Used by borrow-copy.

    Overrides are rung **indices into** ``rung_aspects``, not aspect values. The
    index is the whole point: a consumer looks the rung up in its own budget's rung
    table, so a plan made at one budget stays exact at every other. Emitting the
    aspect instead forced consumers to re-derive the rung by nearest-match against a
    differently-quantized ladder, which is how a planned population stopped matching
    the realized one (see the module docstring).
    """

    keep: list[bool]
    override_rung: list[int | None]
    repeat: list[int]
    populations: dict[int, int]  # rung index -> initial population
    rung_aspects: list[float]
    actions: list[str] = field(default_factory=list)
    copies: list[tuple[int, int]] = field(default_factory=list)


def batch_aligned_target(population: int, batch_size: int) -> int:
    """Smallest multiple of ``batch_size`` that is ``>= population``.

    This is the fill target for borrow/repeat: bringing a saved rung up to a
    batch multiple means the sorter's per-bucket drop-last never discards it.
    With ``batch_size <= 1`` every count is already aligned.
    """
    if population <= 0:
        return 0
    if batch_size <= 1:
        return population
    return math.ceil(population / batch_size) * batch_size


def assign_nearest_rung(aspect: float, rung_aspects: list[float]) -> int:
    """Index of the rung whose aspect is closest to ``aspect`` (ties -> lower index)."""
    return min(range(len(rung_aspects)), key=lambda r: (abs(rung_aspects[r] - aspect), r))


def quantize_resolution(resolution: tuple[float, float], quantization: int) -> tuple[int, int]:
    """Round both dimensions to the nearest multiple of ``quantization``."""
    return (
        round(resolution[0] / quantization) * quantization,
        round(resolution[1] / quantization) * quantization,
    )


def clamp_resolution_to_max(
        resolution: tuple[float, float],
        max_resolution: int,
) -> tuple[float, float]:
    """Scale ``resolution`` down uniformly so neither dim exceeds ``max_resolution``.

    Aspect ratio is preserved (both dims scaled by the same factor). A resolution
    already within the cap is returned unchanged. Used to keep aspect buckets within
    a model's positional-embedding range (e.g. Cosmos/Anima crashes once a latent
    side exceeds its RoPE table), trading the requested pixel budget for a legal one.
    """
    longest = max(resolution)
    if longest <= max_resolution:
        return resolution
    scale = max_resolution / longest
    return (resolution[0] * scale, resolution[1] * scale)


def collapse_close_aspects_map(
        resolutions: list[tuple[int, int]],
        aspect_tolerance: float,
) -> dict[tuple[int, int], tuple[int, int]]:
    """``{resolution: the representative it collapses onto}`` for every input.

    Resolutions whose aspect ratios differ by <= ``aspect_tolerance`` cluster
    together and collapse onto the member closest to the cluster's mean aspect, so
    more images share an exact crop bucket. A non-positive tolerance (or a single
    resolution) maps everything to itself.

    The *map* is the primitive rather than the surviving list, because a caller that
    routes by rung needs to know where a given rung's own resolution ended up -- not
    merely which resolutions survived. :func:`collapse_close_aspects` is the list
    view of the same computation, so the two can never disagree.
    """
    if aspect_tolerance <= 0 or len(resolutions) <= 1:
        return {resolution: resolution for resolution in resolutions}

    sorted_resolutions = sorted(resolutions, key=lambda resolution: resolution[0] / resolution[1])
    grouped_resolutions: list[list[tuple[int, int]]] = []

    for resolution in sorted_resolutions:
        aspect = resolution[0] / resolution[1]
        if not grouped_resolutions:
            grouped_resolutions.append([resolution])
            continue

        previous_group = grouped_resolutions[-1]
        previous_aspect = previous_group[-1][0] / previous_group[-1][1]
        if abs(aspect - previous_aspect) <= aspect_tolerance:
            previous_group.append(resolution)
        else:
            grouped_resolutions.append([resolution])

    collapsed: dict[tuple[int, int], tuple[int, int]] = {}
    for group in grouped_resolutions:
        mean_aspect = sum(h / w for h, w in group) / len(group)
        representative = min(group, key=lambda resolution: abs((resolution[0] / resolution[1]) - mean_aspect))
        for resolution in group:
            collapsed[resolution] = representative

    return collapsed


def collapse_close_aspects(
        resolutions: list[tuple[int, int]],
        aspect_tolerance: float,
) -> list[tuple[int, int]]:
    """The surviving representatives of :func:`collapse_close_aspects_map`, in
    ascending aspect order. A non-positive tolerance (or a single resolution) is a
    no-op that returns the input unchanged."""
    if aspect_tolerance <= 0 or len(resolutions) <= 1:
        return resolutions
    collapsed = collapse_close_aspects_map(resolutions, aspect_tolerance)
    survivors = dict.fromkeys(
        collapsed[resolution]
        for resolution in sorted(collapsed, key=lambda r: r[0] / r[1])
    )
    return list(survivors)


def build_bucket_resolutions(
        target_resolutions: list[int],
        quantization: int,
        aspect_tolerance: float,
        max_resolution: int | None = None,
) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[float]], dict[int, list[tuple[int, int]]]]:
    """Expand each pixel budget into its family of (height, width) crop buckets.

    Returns ``(resolutions_by_budget, aspects_by_budget, rung_resolutions_by_budget)``.
    The first two are the *distinct* surviving buckets at each budget (what the
    dataloader advertises as its possible resolutions). The third is the one that
    makes rebalancing sound: a list parallel to :data:`CANONICAL_RUNG_ASPECTS`
    giving, for every rung, the concrete crop that rung renders to at that budget.

    Several rungs may share an entry -- quantization and ``aspect_tolerance`` merge
    neighbours, and they merge *different* neighbours at different budgets. That is
    exactly why callers must route by rung index and never by aspect value: merging
    can only pool whole rungs into one bucket, so a rung's planned population is
    preserved at every budget, whereas re-deriving a bucket from an aspect float
    against a differently-quantized ladder splits rungs and silently breaks the plan.

    ``max_resolution`` (in pixels, ``None`` => uncapped) hard-caps every bucket's
    longest edge: extreme aspect rungs that would otherwise exceed it are scaled
    down with their aspect preserved (see :func:`clamp_resolution_to_max`). Pass a
    value that is a multiple of ``quantization`` so the post-clamp quantize cannot
    round a capped edge back above the cap. A one-line warning is emitted per build
    listing the rungs that were capped, since their effective pixel budget shrinks.
    """
    resolutions_by_budget: dict[int, list[tuple[int, int]]] = {}
    aspects_by_budget: dict[int, list[float]] = {}
    rung_resolutions_by_budget: dict[int, list[tuple[int, int]]] = {}
    capped_notes: list[tuple[int, tuple[int, int], tuple[int, int]]] = []

    for target_resolution in target_resolutions:
        # normalize the ladder to this pixel budget, one entry per canonical rung
        new_resolutions = [rung_resolution(aspect, target_resolution) for aspect in CANONICAL_RUNG_ASPECTS]
        # hard-cap the longest edge before quantizing so no bucket exceeds the
        # model's positional-embedding range, preserving aspect (see clamp helper)
        if max_resolution is not None:
            capped = []
            for resolution in new_resolutions:
                clamped = clamp_resolution_to_max(resolution, max_resolution)
                if clamped is not resolution:
                    capped_notes.append((
                        target_resolution,
                        quantize_resolution(resolution, quantization),
                        quantize_resolution(clamped, quantization),
                    ))
                capped.append(clamped)
            new_resolutions = capped
        # quantize per rung, then collapse nearby aspects -- keeping the per-rung
        # alignment, so each rung knows which representative it landed on
        per_rung = [quantize_resolution(resolution, quantization) for resolution in new_resolutions]
        collapsed = collapse_close_aspects_map(list(dict.fromkeys(per_rung)), aspect_tolerance)
        rung_resolutions = [collapsed[resolution] for resolution in per_rung]

        # the distinct survivors, in ascending aspect order
        quantized = sorted(dict.fromkeys(rung_resolutions), key=lambda r: r[0] / r[1])

        resolutions_by_budget[target_resolution] = quantized
        aspects_by_budget[target_resolution] = [h / w for (h, w) in quantized]
        rung_resolutions_by_budget[target_resolution] = rung_resolutions

    if capped_notes:
        # Dedupe: the landscape/portrait pair of a rung clamps to the same shapes.
        seen = {(budget, before, after) for budget, before, after in capped_notes}
        print(
            f"[AspectBucketing] WARNING: max_resolution cap {max_resolution}px clamped "
            f"{len(seen)} aspect bucket(s) -- their pixel budget is reduced to fit the "
            f"model's resolution limit:"
        )
        for budget, before, after in sorted(seen):
            print(
                f"  budget {budget}: {before[0]}x{before[1]} -> {after[0]}x{after[1]} "
                f"({format_aspect(before[0] / before[1])})"
            )

    return resolutions_by_budget, aspects_by_budget, rung_resolutions_by_budget


@dataclass(frozen=True)
class EffectiveRungs:
    """Canonical rungs grouped into the finest units the *buckets* can tell apart.

    A batch must be one resolution, so the thing a plan must fill is a bucket. Two
    canonical rungs that render to the same crop at **every** budget can never end up
    in different batches, so planning them separately is pure pessimism: it splits one
    bucket's population across two units and makes each look sparser than it is.

    Grouping across *every* budget (not the current one) is what keeps this safe.
    Rungs that merge at one budget but not another must stay apart, because at the
    budget that separates them they really are two buckets that each need a full batch.

    ``aspects``      -- one representative aspect per effective rung, ascending. What
                        the planner classifies against and labels its histogram with.
    ``canonical``    -- effective index -> a canonical rung index in that group. Any
                        member renders identically at every budget, so the choice is
                        arbitrary; this is the one written to the wire, keeping the
                        emitted override budget-free and unambiguous.
    ``of_canonical`` -- canonical rung index -> its effective index.
    """

    aspects: list[float]
    canonical: list[int]
    of_canonical: list[int]

    def classify(self, aspect: float) -> int:
        """The effective rung an image of ``aspect`` belongs to. Always routed through
        the canonical ladder rather than matched against ``aspects`` directly, so an
        item and its rung can never be decided by two different comparisons."""
        return self.of_canonical[nearest_rung(aspect)]


def group_effective_rungs(rung_resolutions_by_budget: dict[int, list[tuple[int, int]]]) -> EffectiveRungs:
    """Build the :class:`EffectiveRungs` for a set of budgets' rung tables."""
    budgets = sorted(rung_resolutions_by_budget)
    groups: dict[tuple[tuple[int, int], ...], list[int]] = {}
    for rung in range(len(CANONICAL_RUNG_ASPECTS)):
        key = tuple(rung_resolutions_by_budget[budget][rung] for budget in budgets)
        groups.setdefault(key, []).append(rung)

    ordered = sorted(groups.values(), key=lambda rungs: CANONICAL_RUNG_ASPECTS[rungs[0]])
    aspects = [sum(CANONICAL_RUNG_ASPECTS[r] for r in rungs) / len(rungs) for rungs in ordered]
    canonical = [rungs[0] for rungs in ordered]
    of_canonical = [0] * len(CANONICAL_RUNG_ASPECTS)
    for effective, rungs in enumerate(ordered):
        for rung in rungs:
            of_canonical[rung] = effective
    return EffectiveRungs(aspects=aspects, canonical=canonical, of_canonical=of_canonical)


def nearest_rung(aspect: float) -> int:
    """The canonical rung an aspect belongs to -- the classification every consumer
    must share. Budget-free by construction, so a planner and a cropper working at
    different budgets cannot disagree about which rung an image is in."""
    return assign_nearest_rung(aspect, CANONICAL_RUNG_ASPECTS)


def nearest_rung_resolution(
        aspect: float,
        budget: int,
        rung_resolutions_by_budget: dict[int, list[tuple[int, int]]],
) -> tuple[int, int]:
    """The crop ``(height, width)`` an image of ``aspect`` gets at ``budget``.

    The single source of truth for snapping, shared by ``AspectBucketing.__get_bucket``
    (training) and external predictors (the rehearsal anatomy) so they can never
    disagree. Classification happens once against the canonical ladder; the budget
    only decides how that rung is *rendered*. Snapping against the budget's own
    quantized aspects instead -- which this used to do -- is what let a rung's members
    scatter across several buckets and broke every population the planner promised.
    """
    return rung_resolutions_by_budget[budget][nearest_rung(aspect)]


def select_tier(population: int, tiers_ascending: list[BucketTier]) -> BucketTier | None:
    """First tier (smallest ``max_size``) whose threshold ``population`` is below."""
    for tier in tiers_ascending:
        if population < tier.max_size:
            return tier
    return None


def format_aspect(aspect: float) -> str:
    """Human-readable label for an aspect ratio expressed as height / width."""
    if aspect >= 1.0:
        return f"{aspect:.2f}:1"  # portrait / square-ish (h >= w)
    return f"1:{1.0 / aspect:.2f}"  # landscape (w > h)


def format_histogram(populations: dict[int, int], rung_aspects: list[float], width: int = 40) -> str:
    """Render an ASCII bar chart of rung -> population, ordered by aspect."""
    if not populations:
        return "  (no populated buckets)"
    peak = max(populations.values())
    lines = []
    for rung in sorted(populations, key=lambda r: rung_aspects[r]):
        count = populations[rung]
        bar = "#" * max(1, round(count / peak * width)) if count else ""
        lines.append(f"  {format_aspect(rung_aspects[rung]):>9}  {count:>6}  {bar}")
    return "\n".join(lines)


def plan_rebalance(
    item_aspects: list[float],
    rung_aspects: list[float],
    tiers: list[BucketTier],
    batch_size: int,
) -> RebalancePlan:
    """Compute a :class:`RebalancePlan` from item aspect ratios and tier rules.

    ``item_aspects`` is one aspect (height / width) per item, in item index order.
    ``rung_aspects`` is the ladder items are classified against; the plan's rung
    indices point into it. Pipeline callers pass :data:`CANONICAL_RUNG_ASPECTS` so
    the indices mean the same thing at every budget — passing a *budget's* quantized
    ladder instead is the bug the module docstring describes. (Callers outside the
    pipeline may pass their own ladder when they already hold post-snap aspects and
    only want the tier arithmetic; the indices are then theirs to interpret.)

    With no tiers (or no rungs) the plan is a no-op that only reports populations,
    preserving today's behavior exactly.
    """
    n = len(item_aspects)
    keep = [True] * n
    override: list[int | None] = [None] * n
    repeat = [1] * n
    copies: list[tuple[int, int]] = []
    actions: list[str] = []

    if not rung_aspects:
        return RebalancePlan(keep, override, repeat, {}, list(rung_aspects), actions)

    item_rung = [assign_nearest_rung(a, rung_aspects) for a in item_aspects]
    items_by_rung: dict[int, list[int]] = defaultdict(list)
    for i, rung in enumerate(item_rung):
        items_by_rung[rung].append(i)
    populations = {rung: len(items) for rung, items in items_by_rung.items()}

    if not tiers:
        return RebalancePlan(keep, override, repeat, dict(populations), list(rung_aspects), actions)

    tiers_ascending = sorted(tiers, key=lambda t: t.max_size)
    tier_of = {rung: select_tier(populations[rung], tiers_ascending) for rung in populations}

    def strategy_of(rung: int) -> str:
        tier = tier_of[rung]
        return tier.strategy if tier is not None else KEEP

    surviving = {rung for rung in populations if strategy_of(rung) in (KEEP, BORROW, REPEAT)}
    eff = dict(populations)  # effective populations, mutated by donate / borrow

    def label(rung: int) -> str:
        return format_aspect(rung_aspects[rung])

    def nearest_surviving(rung: int) -> int | None:
        candidates = [s for s in surviving if s != rung]
        if not candidates:
            return None
        return min(candidates, key=lambda s: (abs(rung_aspects[s] - rung_aspects[rung]), s))

    # 1) DROP -- discard the rung's items.
    for rung in sorted(populations):
        if strategy_of(rung) == DROP:
            for i in items_by_rung[rung]:
                keep[i] = False
            eff[rung] = 0
            actions.append(f"drop   {label(rung):>9}: {populations[rung]} discarded")

    # 2) DONATE -- reassign the rung's items to the nearest surviving rung.
    for rung in sorted(populations):
        if strategy_of(rung) != DONATE:
            continue
        target = nearest_surviving(rung)
        if target is None:
            surviving.add(rung)  # nothing to donate to: leave it in place
            actions.append(f"donate {label(rung):>9}: no surviving neighbor; kept in place")
            continue
        for i in items_by_rung[rung]:
            override[i] = target
        eff[target] += eff[rung]
        eff[rung] = 0
        actions.append(f"donate {label(rung):>9}: {populations[rung]} -> {label(target)}")

    # 3) BORROW -- lift a sparse rung toward its fill target using items from the
    #    nearest KEEP rungs. ``move`` relocates donor originals (they leave their
    #    home rung, so a donor is never depleted below one full batch). ``copy``
    #    re-crops donor originals into the borrow rung *as extra duplicates* and
    #    leaves them in their home rung -- so donors are never depleted, and the
    #    same image can train at both aspects.
    donor_items = {
        rung: [i for i in items_by_rung[rung] if override[i] is None]
        for rung in populations
        if strategy_of(rung) == KEEP
    }
    borrow_rungs = sorted(
        (rung for rung in populations if strategy_of(rung) == BORROW),
        key=lambda rung: (eff[rung], rung_aspects[rung]),
    )
    for rung in borrow_rungs:
        tier = tier_of[rung]
        is_copy = tier is not None and tier.mode == BORROW_COPY
        need = batch_aligned_target(eff[rung], batch_size) - eff[rung]
        if need <= 0:
            continue
        donors = sorted(donor_items, key=lambda d: (abs(rung_aspects[d] - rung_aspects[rung]), d))
        taken = 0
        for donor in donors:
            if need <= 0:
                break
            if is_copy:
                # copy keeps the donor whole: every original is duplicable, none removed
                available = len(donor_items[donor])
            else:
                # move must leave the donor a viable batch behind
                available = len(donor_items[donor]) - batch_size
            if available <= 0:
                continue
            take = min(available, need)
            chosen = donor_items[donor][:take]
            if is_copy:
                for i in chosen:
                    copies.append((i, rung))
            else:
                for i in chosen:
                    override[i] = rung
                del donor_items[donor][:take]
                eff[donor] -= take
            eff[rung] += take
            need -= take
            taken += take
        verb = "copies from" if is_copy else "from"
        empty = "no neighbor to copy" if is_copy else "no donor surplus"
        if taken:
            actions.append(f"borrow {label(rung):>9}: +{taken} {verb} neighbors -> {eff[rung]}")
        else:
            actions.append(f"borrow {label(rung):>9}: {empty}; left at {eff[rung]}")

    # 4) REPEAT -- oversample the rung's own members up to the fill target.
    for rung in sorted(populations):
        if strategy_of(rung) != REPEAT:
            continue
        members = items_by_rung[rung]
        base = len(members)
        target = batch_aligned_target(eff[rung], batch_size)
        if base == 0 or target <= base:
            continue
        quotient, remainder = divmod(target - base, base)
        for k, i in enumerate(members):
            repeat[i] = 1 + quotient + (1 if k < remainder else 0)
        actions.append(f"repeat {label(rung):>9}: {base} -> {target}")

    return RebalancePlan(keep, override, repeat, dict(populations), list(rung_aspects), actions, copies)


def _allocate_integer(
        weights: dict,
        total: int,
        caps: dict,
) -> dict:
    """Split ``total`` units across keys ~proportional to ``weights``, integer,
    each ``<= caps[key]``, summing to exactly ``total`` (assumes ``sum(caps) >=
    total``). Largest-remainder apportionment, then a capacity sweep for any
    residue left by cap clamping or all-zero weights."""
    keys = list(weights)
    alloc = {k: 0 for k in keys}
    if total <= 0:
        return alloc

    weight_sum = sum(weights[k] for k in keys)
    if weight_sum > 0:
        remainder = {}
        for k in keys:
            ideal = total * weights[k] / weight_sum
            floored = int(ideal)
            alloc[k] = min(caps[k], floored)
            remainder[k] = ideal - floored
        leftover = total - sum(alloc.values())
        for k in sorted(keys, key=lambda k: (remainder[k], weights[k]), reverse=True):
            if leftover <= 0:
                break
            if alloc[k] < caps[k]:
                alloc[k] += 1
                leftover -= 1
    else:
        leftover = total

    # residue (cap clamping or zero weights): fill remaining capacity in order
    if leftover > 0:
        for k in keys:
            if leftover <= 0:
                break
            take = min(caps[k] - alloc[k], leftover)
            alloc[k] += take
            leftover -= take

    return alloc


def plan_bucket_sample_selection(
        bucket_pops: dict,
        group_budgets: dict,
        batch_size: int,
) -> dict:
    """Decide how many items each ``(group, bucket)`` contributes to an epoch so
    that **every selected bucket emits only whole batches** -- the bucket-aware,
    whole-batch-only selection that replaces ``fill_partial_buckets``.

    Args:
        bucket_pops: ``group -> {bucket_key -> available_count}``, the realized
            *post-tier* population (after ``keep``/``repeat`` were applied).
        group_budgets: ``group -> int | None``. An ``int`` is a SAMPLES target
            (draw ~that many items from the group this epoch); ``None`` means
            "take all whole batches" (REPEATS / no subset).
        batch_size: training batch size.

    Returns:
        ``group -> {bucket_key -> count_to_draw}``. The **per-bucket sum across
        groups is always a multiple of ``batch_size``** (so cross-concept mixing
        within a bucket is preserved while every batch stays whole), each cell is
        ``<= bucket_pops[group][bucket]``, and a bucket whose total available is
        below ``batch_size`` is excluded entirely (count 0) -- we never pick a
        bucket that cannot satisfy a full batch. The result is deterministic in
        the inputs, so the per-bucket batch *count* is stable across epochs even
        though *which* members are drawn rotates upstream.
    """
    groups = list(bucket_pops)
    buckets = set()
    for group in groups:
        buckets.update(bucket_pops[group])

    # desired (real-valued) draw per (group, bucket)
    desired: dict = {group: {} for group in groups}
    for group in groups:
        pops = bucket_pops[group]
        total = sum(pops.values())
        budget = group_budgets.get(group)
        if budget is None:
            for bucket, count in pops.items():
                desired[group][bucket] = float(count)
        else:
            effective = min(budget, total)
            for bucket, count in pops.items():
                desired[group][bucket] = (effective * count / total) if total > 0 else 0.0

    result: dict = {group: {bucket: 0 for bucket in bucket_pops[group]} for group in groups}
    for bucket in buckets:
        available = sum(bucket_pops[group].get(bucket, 0) for group in groups)
        capacity_batches = available // batch_size
        if capacity_batches == 0:
            continue  # cannot form a whole batch -> excluded
        wanted = sum(desired[group].get(bucket, 0.0) for group in groups)
        batches = min(capacity_batches, round(wanted / batch_size))
        if batches <= 0:
            continue
        target = batches * batch_size
        weights = {
            group: desired[group].get(bucket, 0.0)
            for group in groups
            if bucket_pops[group].get(bucket, 0) > 0
        }
        caps = {group: bucket_pops[group][bucket] for group in weights}
        for group, count in _allocate_integer(weights, target, caps).items():
            result[group][bucket] = count

    return result


def compose_batch_index_list(
        cells: dict,
        budgets: dict,
        batch_size: int,
        rand,
) -> list:
    """Turn ``(group, bucket) -> [in_index]`` cells into a flat per-sample order
    of whole batches, shared by both batch sorters so they can never disagree.

    Runs :func:`plan_bucket_sample_selection` to decide each cell's draw, draws
    that many members (``rand``-shuffled, so *which* members rotate per epoch while
    the *count* stays deterministic), pools the draws per bucket (preserving
    cross-concept mixing within a bucket), cuts whole ``batch_size`` batches (each
    pool is already a batch multiple), shuffles the batch order, and flattens."""
    bucket_pops: dict = {}
    for (group, bucket), members in cells.items():
        bucket_pops.setdefault(group, {})[bucket] = len(members)
    selection = plan_bucket_sample_selection(bucket_pops, budgets, batch_size)

    by_bucket: dict = {}
    for (group, bucket), members in cells.items():
        count = selection.get(group, {}).get(bucket, 0)
        if count <= 0:
            continue
        members = list(members)
        rand.shuffle(members)
        by_bucket.setdefault(bucket, []).extend(members[:count])

    batches = []
    for bucket, pool in by_bucket.items():
        rand.shuffle(pool)
        for i in range(len(pool) // batch_size):
            batches.append(pool[i * batch_size:(i + 1) * batch_size])
    rand.shuffle(batches)

    index_list: list = []
    for batch in batches:
        index_list.extend(batch)

    # [BUCKET-DIAG] TEMPORARY (remove after step-count reconciliation): the real
    # per-epoch batch shape at the single shared chokepoint, so a live run can be
    # diffed against the anatomy prediction's [BUCKET-DIAG] anatomy line. ``bucket_pops``
    # here is the population AFTER tier keep/repeat AND VariationSorting balancing; the
    # anatomy applies those in the opposite order, so a per-bucket mismatch localizes
    # the divergence. Wrapped — diagnostics must never break a training run.
    try:
        _batches_by_bucket = {str(b): len(p) // batch_size for b, p in sorted(by_bucket.items(), key=lambda kv: str(kv[0]))}
        _selected_pop = {str(b): len(p) for b, p in sorted(by_bucket.items(), key=lambda kv: str(kv[0]))}
        print(
            f"[BUCKET-DIAG] compose bs={batch_size}"
            f" steps_per_epoch={len(index_list) // batch_size}"
            f" cells={len(cells)}"
            f" bucket_pops={bucket_pops}"
            f" budgets={budgets}"
            f" selected_pop_by_bucket={_selected_pop}"
            f" batches_by_bucket={_batches_by_bucket}",
            flush=True,
        )
    except Exception as _diag_err:  # pragma: no cover - diagnostics only
        print(f"[BUCKET-DIAG] compose log failed: {_diag_err}", flush=True)

    return index_list


def realized_bucket_batches(
        selection: dict,
        batch_size: int,
) -> dict:
    """Per-bucket whole-batch count for a :func:`plan_bucket_sample_selection`
    result: ``bucket_key -> batches``. Because each bucket's cross-group total is
    a multiple of ``batch_size``, ``total // batch_size`` is exact. The sum of the
    values is the dataset's optimizer-agnostic ``steps_per_epoch`` (micro-batch
    count) -- what Phase 178 anatomy reports."""
    per_bucket: dict = {}
    for by_bucket in selection.values():
        for bucket, count in by_bucket.items():
            per_bucket[bucket] = per_bucket.get(bucket, 0) + count
    return {bucket: total // batch_size for bucket, total in per_bucket.items() if total > 0}
