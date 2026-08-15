from typing import Any, cast

from tqdm import tqdm

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule
from mgds.util.bucketRebalancing import (
    BucketTier,
    RebalancePlan,
    build_bucket_resolutions,
    format_histogram,
    group_effective_rungs,
    plan_rebalance,
)
from mgds.util.imageAspect import read_image_aspect


class AspectBucketRebalance(
    PipelineModule,
    RandomAccessPipelineModule,
):
    """Path-stage planner + row duplicator for population-aware bucket rebalancing.

    Runs once, right after path collection, before images are loaded. It reads
    each image's (EXIF-corrected) aspect ratio straight from the file header,
    classifies every aspect rung against the configured tiers, and:

    - emits per-row ``keep`` / ``repeat`` / ``override_rung`` tags
      (drop / repeat / donate / borrow-move), and
    - for **borrow-copy**, appends *extra* duplicate rows -- same image path and
      concept, tagged with the borrow rung's aspect -- so the donor trains at both
      its home aspect (the original row) and the borrow aspect (the duplicate).

    Because a copy is a genuine extra row, it flows through load -> crop -> encode
    -> cache as a first-class item: the disk cache mints its own latent at the
    borrow crop, with no cache changes and no dependence on ``image_variations``.

    Downstream, ``AspectBucketing`` runs in *consumer mode*: it does no planning of
    its own and simply renders ``override_rung_out_name`` at the row's budget.

    Aspect ratios are read from file headers here (cheap, no decode) rather than
    from the decoded tensors ``AspectBucketing`` would see; the two agree for all
    normal images. Non-image files (e.g. videos) and unreadable files are left out
    of rebalancing and pass through untouched.
    """

    def __init__(
            self,
            path_in_name: str,
            concept_in_name: str,
            target_resolution_in_name: str,
            enable_target_resolutions_override_in_name: str | None,
            target_resolutions_override_in_name: str | None,
            quantization: int,
            bucket_aspect_tolerance: float,
            batch_size: int,
            min_bucket_tiers: list[BucketTier],
            image_extensions: set[str],
            path_out_name: str,
            concept_out_name: str,
            keep_out_name: str,
            repeat_out_name: str,
            override_rung_out_name: str,
            max_resolution: int | None = None,
    ):
        super(AspectBucketRebalance, self).__init__()

        self.path_in_name = path_in_name
        self.concept_in_name = concept_in_name
        self.target_resolution_in_name = target_resolution_in_name
        self.enable_target_resolutions_override_in_name = enable_target_resolutions_override_in_name
        self.target_resolutions_override_in_name = target_resolutions_override_in_name

        # These no longer decide which rung an image is in -- that is answered by the
        # budget-free canonical ladder. They are needed for the strictly weaker
        # question of which rungs are INDISTINGUISHABLE, i.e. render to the same crop
        # at every budget and so should be planned as one unit (see
        # group_effective_rungs). Must match AspectBucketing's values or the two will
        # pool rungs differently; that costs plan quality, never correctness, because
        # the rung index on the wire is canonical and renders the same either way.
        self.quantization = quantization
        self.bucket_aspect_tolerance = max(0.0, bucket_aspect_tolerance)
        self.max_resolution = max_resolution
        self.batch_size = max(1, batch_size)
        self.min_bucket_tiers = list(min_bucket_tiers) if min_bucket_tiers else []
        self.image_extensions = {ext.lower() for ext in image_extensions}

        self.path_out_name = path_out_name
        self.concept_out_name = concept_out_name
        self.keep_out_name = keep_out_name
        self.repeat_out_name = repeat_out_name
        self.override_rung_out_name = override_rung_out_name

        # Output-row state, computed once in start(). Each output row maps back to a
        # source (upstream) row via _src_index; copy rows reuse their donor's source.
        self._src_index: list[int] = []
        self._keep: list[bool] = []
        self._repeat: list[int] = []
        self._override: list[int | None] = []

    def length(self) -> int:
        return len(self._src_index)

    def get_inputs(self) -> list[str]:
        inputs = [self.path_in_name, self.concept_in_name, self.target_resolution_in_name]
        if self.enable_target_resolutions_override_in_name is not None:
            inputs.append(self.enable_target_resolutions_override_in_name)
        if self.target_resolutions_override_in_name is not None:
            inputs.append(self.target_resolutions_override_in_name)
        return inputs

    def get_outputs(self) -> list[str]:
        return [
            self.path_out_name,
            self.concept_out_name,
            self.keep_out_name,
            self.repeat_out_name,
            self.override_rung_out_name,
        ]

    @staticmethod
    def __is_fixed_resolution(target_resolutions: str) -> bool:
        # A single "WxH" string (no comma) is a fixed crop, not a pixel budget.
        return 'x' in target_resolutions and ',' not in target_resolutions

    def __target_resolutions_string(self, variation: int, index: int) -> Any:
        # The effective resolution spec for a source row, honoring the per-concept
        # override. Mirrors AspectBucketing so the two agree on budget vs. fixed.
        target_resolutions = self._get_previous_item(variation, self.target_resolution_in_name, index)
        if self.enable_target_resolutions_override_in_name is not None \
                and self.target_resolutions_override_in_name is not None:
            enable_override = self._get_previous_item(
                variation, self.enable_target_resolutions_override_in_name, index)
            if enable_override:
                target_resolutions = self._get_previous_item(
                    variation, self.target_resolutions_override_in_name, index)
        return target_resolutions

    def __collect_budgets(self, variation: int) -> list[int]:
        # Mirror AspectBucketing.start(): collect every pixel budget from the global
        # setting and the per-concept overrides, so the reference budget (and thus
        # the rung aspects) match what AspectBucketing will build.
        budgets: set[int] = set()

        def add_from(name: str) -> None:
            for index in range(cast(int, self._get_previous_length(name))):
                spec = cast(str, self._get_previous_item(variation, name, index))
                if not self.__is_fixed_resolution(spec):
                    budgets.update(int(res.strip()) for res in spec.split(','))

        add_from(self.target_resolution_in_name)
        if self.target_resolutions_override_in_name is not None:
            add_from(self.target_resolutions_override_in_name)
        return sorted(budgets)

    def __read_aspect(self, path: str) -> float | None:
        """EXIF-corrected height/width from the file header (shared reader), or None.

        Returns None for non-image extensions and unreadable files; such rows are
        excluded from rebalancing and pass through untouched.
        """
        return read_image_aspect(path, self.image_extensions)

    def start(self, variation: int):
        n = cast(int, self._get_previous_length(self.path_in_name))

        # Identity pass-through until proven otherwise (fixed / non-image rows).
        self._src_index = list(range(n))
        self._keep = [True] * n
        self._repeat = [1] * n
        self._override = [None] * n

        # Classification is the unquantized canonical ladder, shared with
        # AspectBucketing, so a plan made here means the same thing at whatever budget
        # the row is finally cropped at. The budgets are used only to pool rungs no
        # budget can tell apart (see group_effective_rungs), never to decide rung
        # membership -- deriving the rungs from a budget's ladder is the bug this
        # module's plan used to carry.
        budgets = self.__collect_budgets(variation)
        if not budgets:
            # only fixed WxH resolutions: nothing to bucket / rebalance
            return
        effective = group_effective_rungs(
            build_bucket_resolutions(
                budgets, self.quantization, self.bucket_aspect_tolerance, self.max_resolution
            )[2]
        )
        rung_aspects = list(effective.aspects)

        budget_indices: list[int] = []
        budget_aspects: list[float] = []
        print(f"[AspectBucketRebalance] reading aspects for {n} items")
        for index in tqdm(range(n), desc='rebalance: read aspects', unit='items', leave=False):
            if self.__is_fixed_resolution(self.__target_resolutions_string(variation, index)):
                continue
            aspect = self.__read_aspect(cast(str, self._get_previous_item(variation, self.path_in_name, index)))
            if aspect is None:
                continue
            budget_indices.append(index)
            budget_aspects.append(aspect)

        print(
            f"[AspectBucketRebalance] planning {len(budget_indices)} budget-based items; "
            f"{n - len(budget_indices)} fixed/non-image items bypass rebalancing"
        )

        plan = plan_rebalance(budget_aspects, rung_aspects, self.min_bucket_tiers, self.batch_size)
        for j, i in enumerate(budget_indices):
            self._keep[i] = plan.keep[j]
            # Emit the CANONICAL rung: the consumer indexes its own per-budget rung
            # table with it, and every member of an effective group renders the same
            # crop at every budget, so this is the unambiguous form to put on the wire.
            effective_rung = plan.override_rung[j]
            self._override[i] = None if effective_rung is None else effective.canonical[effective_rung]
            self._repeat[i] = plan.repeat[j]

        # Append a re-cropped duplicate row per borrow-copy, sharing the donor's
        # source row but snapped to the borrow rung's aspect.
        for donor_j, rung in plan.copies:
            self._src_index.append(budget_indices[donor_j])
            self._keep.append(True)
            self._repeat.append(1)
            self._override.append(effective.canonical[rung])

        self.__log_diagnostics(plan)

    def __log_diagnostics(self, plan: RebalancePlan) -> None:
        if not plan.populations:
            return
        total = sum(plan.populations.values())
        print(
            f"[AspectBucketRebalance] aspect-rung populations "
            f"({total} budget images across {len(plan.populations)} rungs):"
        )
        print(format_histogram(plan.populations, plan.rung_aspects))
        for line in plan.actions:
            print(f"  {line}")
        if plan.copies:
            print(f"  minted {len(plan.copies)} re-cropped copy rows")

    def get_item(self, variation: int, index: int, requested_name: str | None = None) -> dict:
        src = self._src_index[index]
        return {
            self.path_out_name: self._get_previous_item(variation, self.path_in_name, src),
            self.concept_out_name: self._get_previous_item(variation, self.concept_in_name, src),
            self.keep_out_name: self._keep[index],
            self.repeat_out_name: self._repeat[index],
            self.override_rung_out_name: self._override[index],
        }
