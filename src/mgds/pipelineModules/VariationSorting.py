import hashlib
import json
import math
from typing import Any

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule


class VariationSorting(
    PipelineModule,
    RandomAccessPipelineModule,
):
    def __init__(
            self,
            names: list[str],
            balancing_in_name: str | None = None,
            balancing_strategy_in_name: str | None = None,
            variations_group_in_name: str | list[str] | None = None,
            group_enabled_in_name: str | None = None,
            group_out_name: str | None = None,
            budget_out_name: str | None = None,
    ):
        super(VariationSorting, self).__init__()

        self.names = names

        self.balancing_in_name = balancing_in_name
        self.balancing_strategy_in_name = balancing_strategy_in_name
        self.variations_group_in_names = \
            [variations_group_in_name] if isinstance(variations_group_in_name, str) else variations_group_in_name

        self.group_enabled_in_name = group_enabled_in_name

        # When set, emit per-item tags the batch sorter uses for bucket-aware
        # whole-batch SAMPLES selection: a stable integer balancing-group id and a
        # sample budget (the SAMPLES target; -1 == "take all whole batches", i.e.
        # REPEATS / no subset). SAMPLES groups now pass their *full* population
        # downstream (the sorter does the budgeted draw), so the per-epoch subset is
        # no longer taken here.
        self.group_out_name = group_out_name
        self.budget_out_name = budget_out_name
        self.group_ids = {}
        self.group_budgets = {}

        self.variations_initialized = False

    def length(self) -> int:
        if not self.variations_initialized:
            return self._get_previous_length(self.names[0])
        else:
            return sum(x for x in self.group_output_samples.values())

    def get_inputs(self) -> list[str]:
        return self.names \
            + [self.balancing_in_name] if self.balancing_in_name else [] \
            + [self.balancing_strategy_in_name] if self.balancing_in_name else [] \
            + self.variations_group_in_names if self.balancing_in_name else [] \
            + [self.group_enabled_in_name] if self.balancing_in_name else []

    def get_outputs(self) -> list[str]:
        outputs = list(self.names)
        if self.group_out_name is not None:
            outputs.append(self.group_out_name)
        if self.budget_out_name is not None:
            outputs.append(self.budget_out_name)
        return outputs

    def __string_key(self, data: list[Any]) -> str:
        json_data = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(',', ':'), indent=None)
        return hashlib.sha256(json_data.encode('utf-8')).hexdigest()

    def __init_variations(self):
        """
        Prepares variations before caching starts. Each index is sorted into a group.

        Data is written into three variables.
            self.group_variations, mapping group keys to the number of variations of that group
            self.group_indices, mapping group keys to a list of input indices contained in the group
            self.group_output_samples, mapping group keys to the number of indices in the output for each group
        """
        if self.balancing_in_name is not None:
            group_indices = {}
            group_balancing = {}
            group_balancing_strategy = {}

            for in_index in range(self._get_previous_length(self.balancing_in_name)):
                if self.group_enabled_in_name and not self._get_previous_item(0, self.group_enabled_in_name, in_index):
                    continue

                balancing = self._get_previous_item(0, self.balancing_in_name, in_index)
                balancing_strategy = self._get_previous_item(0, self.balancing_strategy_in_name, in_index)
                group_key = self.__string_key(
                    [self._get_previous_item(0, name, in_index) for name in self.variations_group_in_names]
                )

                if group_key not in group_indices:
                    group_indices[group_key] = []
                group_indices[group_key].append(in_index)

                if group_key not in group_balancing:
                    group_balancing[group_key] = balancing

                if group_key not in group_balancing_strategy:
                    group_balancing_strategy[group_key] = balancing_strategy

            group_output_samples = {}
            group_budgets = {}
            for group_key, balancing in group_balancing.items():
                balancing_strategy = group_balancing_strategy[group_key]
                if balancing_strategy == 'REPEATS':
                    group_output_samples[group_key] = int(math.floor(len(group_indices[group_key]) * balancing))
                    group_budgets[group_key] = -1
                if balancing_strategy == 'SAMPLES':
                    # Pass the full population downstream and let the batch sorter do
                    # the bucket-aware whole-batch draw (the count comes from the
                    # emitted budget tag), instead of taking a bucket-blind subset here.
                    group_output_samples[group_key] = len(group_indices[group_key])
                    group_budgets[group_key] = int(balancing)
        else:
            first_previous_name = self.names[0]

            group_indices = {'': [in_index for in_index in range(self._get_previous_length(first_previous_name))]}
            group_output_samples = {'': len(group_indices[''])}
            group_budgets = {'': -1}

        self.aggregate_cache = {}

        self.group_indices = group_indices
        self.group_output_samples = group_output_samples
        # stable per-group id + budget for the sorter's bucket-aware selection
        self.group_budgets = group_budgets
        self.group_ids = {group_key: i for i, group_key in enumerate(sorted(group_output_samples))}

        # [BUCKET-DIAG] TEMPORARY (remove after step-count reconciliation): how concept
        # balancing expands/subsets each group (REPEATS -> floor(in*balancing)), the
        # upstream of the bucket batch shape. This re-expansion happens AFTER the tier
        # batch-alignment, the suspected source of the prediction-vs-run step gap.
        try:
            _diag = {
                self.group_ids[gk]: {
                    "in": len(group_indices[gk]),
                    "out": group_output_samples[gk],
                    "budget": group_budgets[gk],
                }
                for gk in sorted(group_output_samples)
            }
            print(f"[BUCKET-DIAG] VariationSorting groups(id->in/out/budget)={_diag}", flush=True)
        except Exception as _diag_err:  # pragma: no cover - diagnostics only
            print(f"[BUCKET-DIAG] VariationSorting log failed: {_diag_err}", flush=True)

        self.variations_initialized = True

    def __get_input_index(self, out_variation: int, out_index: int) -> (str, int, int):
        offset = 0
        for group_key, group_output_samples in self.group_output_samples.items():
            if out_index >= group_output_samples + offset:
                offset += group_output_samples
                continue

            local_index = (out_index - offset) + (out_variation * self.group_output_samples[group_key])
            in_variation = (local_index // len(self.group_indices[group_key]))
            group_index = local_index % len(self.group_indices[group_key])
            in_index = self.group_indices[group_key][group_index]

            return group_key, in_variation, group_index, in_index

    def start(self, variation: int):
        if not self.variations_initialized:
            self.__init_variations()


    def get_item(self, variation:int, index: int, requested_name: str = None) -> dict:
        group_key, in_variation, group_index, in_index = self.__get_input_index(variation, index)
        if requested_name == self.group_out_name:
            return {requested_name: self.group_ids[group_key]}
        if requested_name == self.budget_out_name:
            return {requested_name: self.group_budgets[group_key]}
        value = self._get_previous_item(variation, requested_name, in_index)
        return {
            requested_name: value
        }
