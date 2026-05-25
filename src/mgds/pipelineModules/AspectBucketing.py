import itertools
import math
from typing import Any, cast

import numpy as np

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule
from mgds.util.bucketRebalancing import (
    BucketTier,
    RebalancePlan,
    format_histogram,
    plan_rebalance,
)


class AspectBucketing(
    PipelineModule,
    RandomAccessPipelineModule,
):

    # all possible target aspect ratios
    all_possible_input_aspects = [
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

    def __init__(
            self,
            quantization: int,
            resolution_in_name: str,
            target_resolution_in_name: str,
            enable_target_resolutions_override_in_name: str,
            target_resolutions_override_in_name: str,
            target_frames_in_name: str,
            frame_dim_enabled: bool,
            bucket_aspect_tolerance: float,
            scale_resolution_out_name: str,
            crop_resolution_out_name: str,
            possible_resolutions_out_name: str,
            batch_size: int = 1,
            min_bucket_tiers: list[BucketTier] | None = None,
            keep_out_name: str | None = None,
            repeat_out_name: str | None = None,
    ):
        super(AspectBucketing, self).__init__()

        self.quantization = quantization
        self.resolution_in_name = resolution_in_name

        self.target_resolutions_in_name = target_resolution_in_name
        self.enable_target_resolutions_override_in_name = enable_target_resolutions_override_in_name
        self.target_resolutions_override_in_name = target_resolutions_override_in_name
        self.target_frames_in_name = target_frames_in_name
        self.frame_dim_enabled = frame_dim_enabled
        self.bucket_aspect_tolerance = max(0.0, bucket_aspect_tolerance)

        self.scale_resolution_out_name = scale_resolution_out_name
        self.crop_resolution_out_name = crop_resolution_out_name
        self.possible_resolutions_out_name = possible_resolutions_out_name

        # Population-aware rebalancing (opt-in). With no tiers and no keep/repeat
        # out names wired, behavior is identical to upstream except for an
        # always-printed population histogram (see start()).
        self.batch_size = max(1, batch_size)
        self.min_bucket_tiers = list(min_bucket_tiers) if min_bucket_tiers else []
        self.keep_out_name = keep_out_name
        self.repeat_out_name = repeat_out_name

        self.bucket_resolutions = {}
        self.bucket_aspects = {}
        self.flattened_possible_resolutions = []

        # Per-item rebalance decisions, computed once in start() (None => not yet
        # planned / no buckets => upstream behavior). Indexed by item index.
        self.rung_aspects: list[float] = []
        self._keep: list[bool] | None = None
        self._override_aspect: list[float | None] | None = None
        self._repeat: list[int] | None = None

    def length(self) -> int:
        return self._get_previous_length(self.resolution_in_name)

    def get_inputs(self) -> list[str]:
        return [
            self.resolution_in_name,
            self.target_resolutions_in_name,
            self.enable_target_resolutions_override_in_name,
            self.target_resolutions_override_in_name,
            self.target_frames_in_name,
        ]

    def get_outputs(self) -> list[str]:
        outputs = [self.scale_resolution_out_name, self.crop_resolution_out_name, self.possible_resolutions_out_name]
        if self.keep_out_name is not None:
            outputs.append(self.keep_out_name)
        if self.repeat_out_name is not None:
            outputs.append(self.repeat_out_name)
        return outputs

    def __quantize_resolution(self, resolution: tuple[float, float], quantization: int) -> tuple[int, int]:
        return (
            round(resolution[0] / quantization) * quantization,
            round(resolution[1] / quantization) * quantization,
        )

    def __create_automatic_buckets(
            self,
            target_resolutions: list[int],
    ) -> tuple[dict[int, list[tuple[int, int]]], dict[int, list[float]]]:

        possible_resolutions = {}
        possible_aspects = {}

        for target_resolution in target_resolutions:
            # normalize to the same pixel count
            new_resolutions = [(
                h / math.sqrt(h * w) * target_resolution,
                w / math.sqrt(h * w) * target_resolution
            ) for (h, w) in self.all_possible_input_aspects]

            # add inverted dimensions
            new_resolutions = new_resolutions + [(w, h) for (h, w) in new_resolutions]

            # quantization
            new_resolutions = [self.__quantize_resolution(resolution, self.quantization) for resolution in
                               new_resolutions]

            # remove duplicates
            new_resolutions = list(set(new_resolutions))

            # Optionally collapse nearby aspect ratios onto a shared crop
            # resolution so more samples land in the same exact batch bucket.
            new_resolutions = self.__collapse_close_aspects(new_resolutions)

            # add to lists
            possible_resolutions[target_resolution] = new_resolutions
            possible_aspects[target_resolution] = [h / w for (h, w) in new_resolutions]

        return possible_resolutions, possible_aspects

    def __collapse_close_aspects(
            self,
            resolutions: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        if self.bucket_aspect_tolerance <= 0 or len(resolutions) <= 1:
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
            if abs(aspect - previous_aspect) <= self.bucket_aspect_tolerance:
                previous_group.append(resolution)
            else:
                grouped_resolutions.append([resolution])

        collapsed_resolutions = []
        for group in grouped_resolutions:
            mean_aspect = sum(h / w for h, w in group) / len(group)
            representative = min(
                group,
                key=lambda resolution: abs((resolution[0] / resolution[1]) - mean_aspect)
            )
            collapsed_resolutions.append(representative)

        return collapsed_resolutions

    def __get_bucket(self, aspect: float, target_resolution: int) -> tuple[int, int]:
        bucket_index = np.argmin(abs(self.bucket_aspects[target_resolution] - aspect))
        return self.bucket_resolutions[target_resolution][bucket_index]

    @staticmethod
    def __is_fixed_resolution(target_resolutions: str) -> bool:
        # A single "WxH" string (no comma) is a fixed crop, not a pixel budget.
        return 'x' in target_resolutions and ',' not in target_resolutions

    def __target_resolutions_string(self, variation: int, index: int) -> Any:
        # The effective resolution spec for an item, honoring the per-concept
        # override. Shared by start() (planning) and get_item() (execution) so
        # both agree on which items are budget-based vs. fixed WxH.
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

        self.bucket_resolutions, self.bucket_aspects = \
            self.__create_automatic_buckets(list(possible_target_resolutions))

        self.flattened_possible_resolutions = list(
            set(sum(self.bucket_resolutions.values(), [])) | possible_fixed_resolutions
        )
        if self.frame_dim_enabled:
            self.flattened_possible_resolutions = \
                list((f, *r) for f, r in itertools.product(possible_frames, self.flattened_possible_resolutions))

        # Plan population rebalancing once, while bucket_aspects is still a plain
        # dict of float lists (before the numpy conversion below). Populations are
        # budget- and variation-invariant, so a single plan serves every epoch.
        if self._keep is None:
            self.__compute_rebalance_plan(variation)

        self.bucket_aspects = {k: np.array(v) for (k, v) in self.bucket_aspects.items()}

    def __compute_rebalance_plan(self, variation: int) -> None:
        n = cast(int, self._get_previous_length(self.resolution_in_name))
        keep = [True] * n
        override: list[float | None] = [None] * n
        repeat = [1] * n

        if not self.bucket_aspects:
            # only fixed WxH resolutions: nothing to bucket / rebalance
            self._keep, self._override_aspect, self._repeat = keep, override, repeat
            return

        # Canonical aspect rungs from a reference budget. Rung membership is the
        # same at every budget, so the choice of reference is immaterial; the
        # largest budget minimizes quantization distortion.
        reference_budget = max(self.bucket_aspects)
        self.rung_aspects = list(self.bucket_aspects[reference_budget])

        # Plan only over budget-based items; fixed-WxH items bypass bucketing and
        # keep their defaults (kept, no override, no repeat).
        budget_indices: list[int] = []
        budget_aspects: list[float] = []
        for index in range(n):
            if self.__is_fixed_resolution(self.__target_resolutions_string(variation, index)):
                continue
            res = self._get_previous_item(variation, self.resolution_in_name, index)
            budget_indices.append(index)
            budget_aspects.append(res[-2] / res[-1])

        plan = plan_rebalance(budget_aspects, self.rung_aspects, self.min_bucket_tiers, self.batch_size)
        for j, i in enumerate(budget_indices):
            keep[i] = plan.keep[j]
            override[i] = plan.override_aspect[j]
            repeat[i] = plan.repeat[j]

        self._keep, self._override_aspect, self._repeat = keep, override, repeat
        self.__log_diagnostics(plan)

    def __log_diagnostics(self, plan: RebalancePlan) -> None:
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
        resolution = cast(tuple, self._get_previous_item(variation, self.resolution_in_name, index))
        aspect = resolution[-2] / resolution[-1]
        target_resolutions = self.__target_resolutions_string(variation, index)

        if self.__is_fixed_resolution(target_resolutions):
            res = target_resolutions.strip().split('x')
            target_resolution = self.__quantize_resolution(
                (int(res[1]), int(res[0])), self.quantization
            )
        else:
            target_resolutions = [int(res.strip()) for res in target_resolutions.split(',')]

            budget = rand.choice(target_resolutions)
            # Honor a planned rung override (donate / borrow-move); otherwise snap
            # to the bucket nearest the image's native aspect, as upstream does.
            override = self._override_aspect[index] if self._override_aspect is not None else None
            snap_aspect = override if override is not None else aspect
            target_resolution = self.__get_bucket(snap_aspect, budget)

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
