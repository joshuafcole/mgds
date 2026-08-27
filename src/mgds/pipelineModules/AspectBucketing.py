import itertools
from typing import Any

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule
from mgds.util.bucketRebalancing import (
    ASPECT_LADDER,
    CANONICAL_RUNG_ASPECTS,
    BucketTier,
    RebalancePlan,
    build_bucket_resolutions,
    collapse_close_aspects,
    format_histogram,
    group_effective_rungs,
    nearest_rung,
    plan_rebalance,
    quantize_resolution,
)


class AspectBucketing(
    PipelineModule,
    RandomAccessPipelineModule,
):

    # all possible target aspect ratios (canonical ladder; shared with the planner)
    all_possible_input_aspects = ASPECT_LADDER

    def __init__(
            self,
            quantization: int,
            resolution_in_name: str,
            target_resolution_in_name: str,
            enable_target_resolutions_override_in_name: str,
            target_resolutions_override_in_name: str,
            target_frames_in_name: str,
            frame_dim_enabled: bool,
            scale_resolution_out_name: str,
            crop_resolution_out_name: str,
            possible_resolutions_out_name: str,
            bucket_aspect_tolerance: float = 0.0,
            batch_size: int = 1,
            min_bucket_tiers: list[BucketTier] | None = None,
            keep_out_name: str | None = None,
            repeat_out_name: str | None = None,
            override_rung_in_name: str | None = None,
            resolution_mode: str = "split",
            max_resolution: int | None = None,
    ):
        super(AspectBucketing, self).__init__()

        self.quantization = quantization
        self.resolution_in_name = resolution_in_name

        self.target_resolutions_in_name = target_resolution_in_name
        self.enable_target_resolutions_override_in_name = enable_target_resolutions_override_in_name
        self.target_resolutions_override_in_name = target_resolutions_override_in_name
        self.target_frames_in_name = target_frames_in_name
        self.frame_dim_enabled = frame_dim_enabled

        self.scale_resolution_out_name = scale_resolution_out_name
        self.crop_resolution_out_name = crop_resolution_out_name
        self.possible_resolutions_out_name = possible_resolutions_out_name
        self.bucket_aspect_tolerance = max(0.0, bucket_aspect_tolerance)

        # Hard cap on a bucket's longest edge (pixels, None => uncapped). Keeps
        # extreme aspect rungs inside a model's positional-embedding range; see
        # build_bucket_resolutions / clamp_resolution_to_max.
        self.max_resolution = max_resolution

        # Population-aware rebalancing (opt-in). With no tiers and no keep/repeat
        # out names wired, behaviour is identical to before except for a population
        # histogram printed once per start().
        self.batch_size = max(1, batch_size)
        self.min_bucket_tiers = list(min_bucket_tiers) if min_bucket_tiers else []
        self.keep_out_name = keep_out_name
        self.repeat_out_name = repeat_out_name
        # Consumer mode: when set, an upstream planner (AspectBucketRebalance) has
        # already decided every row's fate and supplies the per-row override *rung*
        # through this field. This module then plans nothing of its own -- it just
        # renders the supplied rung at the row's budget. Needed for borrow-copy,
        # whose duplicate rows can only be minted before images are loaded.
        # None => self-plan from min_bucket_tiers.
        self.override_rung_in_name = override_rung_in_name

        # Multi-resolution budget selection.
        #
        # "split" (default, unchanged): each image picks ONE budget at random,
        # seeded per (variation, index) -- so a single epoch scatters an aspect rung
        # across every budget, fragmenting a small dataset into sub-batch buckets
        # that then get dropped.
        #
        # "rotate": the whole epoch trains at one budget (seeded per variation, not
        # per index), so an aspect rung is no longer split across budgets. Steps per
        # epoch become constant and predictable, and the budget rotates as the
        # variation advances, giving multi-scale coverage over the run instead of
        # within each epoch.
        #
        # Rung membership is budget-free either way -- it is the *rendering* of a
        # rung that differs per budget, which is why rows carry rung indices and
        # never aspect values.
        self.resolution_mode = resolution_mode

        self.bucket_resolutions = {}
        self.bucket_aspects = {}
        # budget -> one concrete crop per CANONICAL_RUNG_ASPECTS index. THE snap
        # table: classification is budget-free, only the rendering is per-budget.
        self.rung_resolutions: dict[int, list[tuple[int, int]]] = {}
        self.flattened_possible_resolutions = []

        # Per-item rebalance decisions, computed once in start() (None => not yet
        # planned / no buckets => prior behaviour). Indexed by item index.
        self.rung_aspects: list[float] = list(CANONICAL_RUNG_ASPECTS)
        self._keep: list[bool] | None = None
        self._override_rung: list[int | None] | None = None
        self._repeat: list[int] | None = None

    def length(self) -> int:
        return self._get_previous_length(self.resolution_in_name)

    def get_inputs(self) -> list[str]:
        inputs = [
            self.resolution_in_name,
            self.target_resolutions_in_name,
            self.enable_target_resolutions_override_in_name,
            self.target_resolutions_override_in_name,
            self.target_frames_in_name,
        ]
        if self.override_rung_in_name is not None:
            inputs.append(self.override_rung_in_name)
        return inputs

    def get_outputs(self) -> list[str]:
        outputs = [self.scale_resolution_out_name, self.crop_resolution_out_name, self.possible_resolutions_out_name]
        if self.keep_out_name is not None:
            outputs.append(self.keep_out_name)
        if self.repeat_out_name is not None:
            outputs.append(self.repeat_out_name)
        return outputs

    def __quantize_resolution(self, resolution: tuple[float, float], quantization: int) -> tuple[int, int]:
        return quantize_resolution(resolution, quantization)

    def __create_automatic_buckets(
            self,
            target_resolutions: list[int],
    ) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[float]], dict[int, list[tuple[int, int]]]]:
        # Delegate to the shared ladder builder so the rebalancing planner and this
        # module agree, bit-for-bit, on which rung an image lands in. The third
        # return value is the per-budget rung table: one concrete crop per canonical
        # rung, which is what get_item snaps through.
        return build_bucket_resolutions(
            target_resolutions, self.quantization, self.bucket_aspect_tolerance, self.max_resolution
        )

    def __collapse_close_aspects(
            self,
            resolutions: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """Merge buckets whose aspect ratios differ by no more than the tolerance.

        Every bucket costs samples to drop-last, and the loss falls hardest on
        small datasets, where a bucket may hold fewer images than one batch. Two
        buckets that differ by e.g. 1.3333 vs 1.3125 are not meaningfully
        different crops, but they are different batches.

        Delegates to the shared primitive so the bucket ladder built here and the
        one the planner reasons about can never diverge; see
        ``collapse_close_aspects_map`` for the anchor-bounded grouping rule.
        """
        return collapse_close_aspects(resolutions, self.bucket_aspect_tolerance)

    def __get_bucket(self, rung: int, target_resolution: int) -> tuple[int, int]:
        # A rung renders to exactly one crop per budget. Never re-derive the rung
        # from an aspect here: that round-trip is what lets a rung's members scatter
        # across buckets and breaks the planner's populations.
        return self.rung_resolutions[target_resolution][rung]

    @staticmethod
    def __is_fixed_resolution(target_resolutions: str) -> bool:
        # A single "WxH" string (no comma) is a fixed crop, not a pixel budget.
        return 'x' in target_resolutions and ',' not in target_resolutions

    def __target_resolutions_string(self, variation: int, index: int) -> Any:
        # The effective resolution spec for an item, honouring the per-concept
        # override. Shared by start() (planning) and get_item() (execution) so both
        # agree on which items are budget-based and which are fixed WxH.
        target_resolutions = self._get_previous_item(variation, self.target_resolutions_in_name, index)
        if self.enable_target_resolutions_override_in_name is not None:
            enable_resolution_override = self._get_previous_item(
                variation, self.enable_target_resolutions_override_in_name, index)
            if enable_resolution_override:
                target_resolutions = self._get_previous_item(
                    variation, self.target_resolutions_override_in_name, index)
        return target_resolutions

    def get_meta(self, variation: int, name: str) -> Any:
        if name == self.possible_resolutions_out_name:
            return self.flattened_possible_resolutions
        else:
            return None

    def start(self, variation: int):
        possible_target_resolutions = set()
        possible_fixed_resolutions = set()
        possible_frames = {1}

        for index in range(self._get_previous_length(self.target_resolutions_in_name)):
            resolutions = self._get_previous_item(variation, self.target_resolutions_in_name, index)
            if 'x' in resolutions and ',' not in resolutions:
                res = resolutions.strip().split('x')
                possible_fixed_resolutions.add(
                    self.__quantize_resolution(
                        (int(res[1]), int(res[0])), self.quantization
                    )
                )
            else:
                possible_target_resolutions |= set([int(res.strip()) for res in resolutions.split(',')])

        if self.target_resolutions_override_in_name is not None:
            for index in range(self._get_previous_length(self.target_resolutions_override_in_name)):
                resolutions = self._get_previous_item(variation, self.target_resolutions_override_in_name, index)
                if 'x' in resolutions and ',' not in resolutions:
                    res = resolutions.strip().split('x')
                    possible_fixed_resolutions.add(
                        self.__quantize_resolution(
                            (int(res[1]), int(res[0])), self.quantization
                        )
                    )
                else:
                    possible_target_resolutions |= set([int(res.strip()) for res in resolutions.split(',')])

        for index in range(self._get_previous_length(self.target_frames_in_name)):
            frames = self._get_previous_item(variation, self.target_frames_in_name, index)
            possible_frames.add(int(frames))

        self.bucket_resolutions, self.bucket_aspects, self.rung_resolutions = \
            self.__create_automatic_buckets(list(possible_target_resolutions))

        self.flattened_possible_resolutions = list(
            set(sum(self.bucket_resolutions.values(), [])) | possible_fixed_resolutions
        )
        if self.frame_dim_enabled:
            self.flattened_possible_resolutions = \
                list((f, *r) for f, r in itertools.product(possible_frames, self.flattened_possible_resolutions))

        # Plan population rebalancing once. Rung populations are budget- and
        # variation-invariant -- items are classified against CANONICAL_RUNG_ASPECTS,
        # which no budget touches -- so a single plan serves every epoch and budget.
        # In consumer mode the plan was made upstream and arrives per-row as a tag,
        # so we skip planning entirely.
        if self.override_rung_in_name is None and self._keep is None:
            self.__compute_rebalance_plan(variation)

    def __compute_rebalance_plan(self, variation: int) -> None:
        n = self._get_previous_length(self.resolution_in_name)
        keep = [True] * n
        override: list[int | None] = [None] * n
        repeat = [1] * n

        if not self.bucket_aspects:
            # only fixed WxH resolutions: nothing to bucket or rebalance
            self._keep, self._override_rung, self._repeat = keep, override, repeat
            return

        # Plan over EFFECTIVE rungs -- canonical rungs pooled where every budget
        # renders them to the same crop. They cannot land in different batches, so
        # planning them apart would understate each one's population and trigger
        # borrows that were never needed.
        effective = group_effective_rungs(self.rung_resolutions)
        self.rung_aspects = list(effective.aspects)

        # Plan only over budget-based items; fixed-WxH items bypass bucketing and
        # keep their defaults (kept, no override, no repeat).
        budget_indices: list[int] = []
        budget_aspects: list[float] = []
        for index in range(n):
            if self.__is_fixed_resolution(self.__target_resolutions_string(variation, index)):
                continue
            resolution = self._get_previous_item(variation, self.resolution_in_name, index)
            budget_indices.append(index)
            budget_aspects.append(resolution[-2] / resolution[-1])

        plan = plan_rebalance(budget_aspects, self.rung_aspects, self.min_bucket_tiers, self.batch_size)
        for j, i in enumerate(budget_indices):
            keep[i] = plan.keep[j]
            # Store the CANONICAL rung: get_item indexes the per-budget rung table
            # directly, and any member of an effective group renders identically at
            # every budget, so the canonical index is the unambiguous form to carry.
            effective_rung = plan.override_rung[j]
            override[i] = None if effective_rung is None else effective.canonical[effective_rung]
            repeat[i] = plan.repeat[j]

        self._keep, self._override_rung, self._repeat = keep, override, repeat
        self.__log_diagnostics(plan)

    def __log_diagnostics(self, plan: RebalancePlan) -> None:
        """Report what bucketing did to the dataset.

        Printed whenever bucketing is active, tiers or not: the population
        histogram is the first time a user can see that an aspect holds fewer
        images than one batch and is about to contribute nothing.
        """
        if not plan.populations:
            return
        total = sum(plan.populations.values())
        print(
            f"[AspectBucketing] aspect-rung populations "
            f"({total} budget images across {len(plan.populations)} rungs):"
        )
        print(format_histogram(plan.populations, plan.rung_aspects))
        for line in plan.actions:
            print(f"  {line}")

    def get_item(self, variation: int, index: int, requested_name: str = None) -> dict:
        rand = self._get_rand(variation, index)
        resolution = self._get_previous_item(variation, self.resolution_in_name, index)
        aspect = resolution[-2] / resolution[-1]
        target_resolutions = self.__target_resolutions_string(variation, index)

        if self.__is_fixed_resolution(target_resolutions):
            res = target_resolutions.strip().split('x')
            target_resolution = self.__quantize_resolution(
                (int(res[1]), int(res[0])), self.quantization
            )
        else:
            target_resolutions = [int(res.strip()) for res in target_resolutions.split(',')]

            if self.resolution_mode == "rotate" and len(target_resolutions) > 1:
                # One budget for the whole epoch: seed per-variation (the index
                # defaults to -1), so every row in the epoch picks the same budget.
                budget = self._get_rand(variation).choice(target_resolutions)
            else:
                budget = rand.choice(target_resolutions)
            # Honour a planned rung override (donate / borrow-move, or a borrow-copy
            # duplicate row in consumer mode); otherwise take
            # the rung nearest the image's native aspect. Either way it is a rung
            # *index*, so the row lands in the same rung whichever budget this epoch
            # drew -- only the rendering of that rung differs, which is what keeps
            # the planner's populations true.
            if self.override_rung_in_name is not None:
                override = self._get_previous_item(variation, self.override_rung_in_name, index)
            else:
                override = self._override_rung[index] if self._override_rung is not None else None
            rung = override if override is not None else nearest_rung(aspect)
            target_resolution = self.__get_bucket(rung, budget)

        target_aspect = target_resolution[-2] / target_resolution[-1]

        if aspect > target_aspect:
            scale = target_resolution[-1] / resolution[-1]
            scale_resolution = (
                *resolution[:-2],
                round(resolution[-2] * scale),
                target_resolution[-1]
            )
        else:
            scale = target_resolution[-2] / resolution[-2]
            scale_resolution = (
                *resolution[:-2],
                target_resolution[-2],
                round(resolution[-1] * scale)
            )

        target_resolution = (
            *resolution[:-2],
            *target_resolution
        )

        result = {
            self.scale_resolution_out_name: scale_resolution,
            self.crop_resolution_out_name: target_resolution,
        }
        if self.keep_out_name is not None:
            result[self.keep_out_name] = self._keep[index] if self._keep is not None else True
        if self.repeat_out_name is not None:
            result[self.repeat_out_name] = self._repeat[index] if self._repeat is not None else 1
        return result
