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
BORROW_COPY = "copy"  # donor keeps it too (Phase 3: needs re-cropped duplicates; not executed yet)

_STRATEGIES = frozenset({KEEP, DROP, DONATE, BORROW, REPEAT})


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
                              one (``None`` => unchanged). Used by donate / borrow.
    ``repeat[i]``          -- emit item ``i`` this many times (``>= 1``). Used by repeat.
    """

    keep: list[bool]
    override_aspect: list[float | None]
    repeat: list[int]
    populations: dict[int, int]  # rung index -> initial population
    rung_aspects: list[float]
    actions: list[str] = field(default_factory=list)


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

    # 3) BORROW (move) -- pull originals from the nearest KEEP rungs to reach the
    #    fill target. A donor is never depleted below one full batch.
    moveable = {
        rung: [i for i in items_by_rung[rung] if override[i] is None]
        for rung in populations
        if strategy_of(rung) == KEEP
    }
    borrow_rungs = sorted(
        (rung for rung in populations if strategy_of(rung) == BORROW),
        key=lambda rung: (eff[rung], rung_aspects[rung]),
    )
    for rung in borrow_rungs:
        if tier_of[rung].mode == BORROW_COPY:
            actions.append(f"borrow {label(rung):>9}: copy mode not yet supported; using move")
        need = batch_aligned_target(eff[rung], batch_size) - eff[rung]
        if need <= 0:
            continue
        donors = sorted(moveable, key=lambda d: (abs(rung_aspects[d] - rung_aspects[rung]), d))
        borrowed = 0
        for donor in donors:
            if need <= 0:
                break
            available = len(moveable[donor]) - batch_size
            if available <= 0:
                continue
            take = min(available, need)
            for i in moveable[donor][:take]:
                override[i] = rung_aspects[rung]
            del moveable[donor][:take]
            eff[donor] -= take
            eff[rung] += take
            need -= take
            borrowed += take
        if borrowed:
            actions.append(f"borrow {label(rung):>9}: +{borrowed} from neighbors -> {eff[rung]}")
        else:
            actions.append(f"borrow {label(rung):>9}: no donor surplus; left at {eff[rung]}")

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

    return RebalancePlan(keep, override, repeat, dict(populations), list(rung_aspects), actions)
