"""Population-aware aspect-bucket rebalancing (pure, dependency-light core).

This module decides what to do with sparse aspect buckets *before* images are
cropped, so that buckets too small to form a training batch are not silently
dropped by the batch sorter's per-bucket drop-last.

It operates on aspect **rungs** -- the budget-invariant rungs of the aspect
ladder -- rather than per-budget pixel resolutions. An image's nearest rung is
the same regardless of which pixel budget it is rendered at, so a single plan
applies across all budgets.

No torch/numpy import on purpose: the planning logic is plain Python so it can be
unit-tested in isolation. ``AspectBucketing`` consumes the plan and translates
rung overrides into concrete crop resolutions in the chosen budget.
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

    ``keep[i]``            -- ``False`` => drop item ``i`` before batching.
    ``override_aspect[i]`` -- snap item ``i`` to this aspect instead of its native
                              one (``None`` => unchanged). Used by donate / borrow-move.
    ``repeat[i]``          -- emit item ``i`` this many times (``>= 1``). Used by repeat.
    ``copies``             -- ``(item, aspect)`` pairs: emit an *extra* re-cropped
                              duplicate of ``item`` snapped to ``aspect``, leaving the
                              original untouched. Used by borrow-copy.
    """

    keep: list[bool]
    override_aspect: list[float | None]
    repeat: list[int]
    populations: dict[int, int]  # rung index -> initial population
    rung_aspects: list[float]
    actions: list[str] = field(default_factory=list)
    copies: list[tuple[int, float]] = field(default_factory=list)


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


def collapse_close_aspects(
        resolutions: list[tuple[int, int]],
        aspect_tolerance: float,
) -> list[tuple[int, int]]:
    """Merge resolutions whose aspect ratios differ by <= ``aspect_tolerance``.

    Each cluster of nearby aspects collapses onto the member closest to the
    cluster's mean aspect, so more images share an exact crop bucket. A
    non-positive tolerance (or a single resolution) is a no-op.
    """
    if aspect_tolerance <= 0 or len(resolutions) <= 1:
        return resolutions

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

    collapsed_resolutions = []
    for group in grouped_resolutions:
        mean_aspect = sum(h / w for h, w in group) / len(group)
        representative = min(group, key=lambda resolution: abs((resolution[0] / resolution[1]) - mean_aspect))
        collapsed_resolutions.append(representative)

    return collapsed_resolutions


def build_bucket_resolutions(
        target_resolutions: list[int],
        quantization: int,
        aspect_tolerance: float,
) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[float]]]:
    """Expand each pixel budget into its family of (height, width) crop buckets.

    Returns ``(resolutions_by_budget, aspects_by_budget)``. This is the single
    source of truth for the aspect ladder, shared by ``AspectBucketing`` (which
    needs the concrete resolutions) and the rebalancing planner (which needs the
    rung aspects), so they can never disagree on rung membership.
    """
    resolutions_by_budget: dict[int, list[tuple[int, int]]] = {}
    aspects_by_budget: dict[int, list[float]] = {}

    for target_resolution in target_resolutions:
        # normalize the ladder to this pixel budget
        new_resolutions = [(
            h / math.sqrt(h * w) * target_resolution,
            w / math.sqrt(h * w) * target_resolution,
        ) for (h, w) in ASPECT_LADDER]
        # add inverted dimensions (landscape variants)
        new_resolutions = new_resolutions + [(w, h) for (h, w) in new_resolutions]
        # quantize, dedupe, optionally collapse nearby aspects
        quantized = [quantize_resolution(resolution, quantization) for resolution in new_resolutions]
        quantized = list(set(quantized))
        quantized = collapse_close_aspects(quantized, aspect_tolerance)

        resolutions_by_budget[target_resolution] = quantized
        aspects_by_budget[target_resolution] = [h / w for (h, w) in quantized]

    return resolutions_by_budget, aspects_by_budget


def reference_rung_aspects(aspects_by_budget: dict[int, list[float]]) -> list[float]:
    """The canonical rung aspects: those of the largest budget (least quantization
    distortion). Rung membership is budget-invariant, so the choice is immaterial
    beyond numerical precision. Returns ``[]`` when there are no budgets."""
    if not aspects_by_budget:
        return []
    return list(aspects_by_budget[max(aspects_by_budget)])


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
    ``rung_aspects`` is the canonical aspect ladder (the surviving bucket aspects
    of a reference budget). With no tiers (or no rungs) the plan is a no-op that
    only reports populations, preserving today's behavior exactly.
    """
    n = len(item_aspects)
    keep = [True] * n
    override: list[float | None] = [None] * n
    repeat = [1] * n
    copies: list[tuple[int, float]] = []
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
            override[i] = rung_aspects[target]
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
                    copies.append((i, rung_aspects[rung]))
            else:
                for i in chosen:
                    override[i] = rung_aspects[rung]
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
