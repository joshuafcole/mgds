from typing import cast

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.SingleVariationRandomAccessPipelineModule import SingleVariationRandomAccessPipelineModule
from mgds.util.bucketRebalancing import compose_batch_index_list


class AspectBatchSorting(
    PipelineModule,
    SingleVariationRandomAccessPipelineModule,
):
    def __init__(
            self,
            resolution_in_name: str,
            names: list[str],
            batch_size: int,
            keep_in_name: str | None = None,
            repeat_in_name: str | None = None,
            group_in_name: str | None = None,
            budget_in_name: str | None = None,
    ):
        super(AspectBatchSorting, self).__init__()
        self.resolution_in_name = resolution_in_name
        self.names = names
        self.batch_size = batch_size
        # Optional population-rebalancing tags from AspectBucketing. When unset,
        # behavior is identical to upstream (no skips, no duplication).
        self.keep_in_name = keep_in_name
        self.repeat_in_name = repeat_in_name
        # Optional balancing inputs for bucket-aware whole-batch selection: a
        # per-item balancing-group id and a per-item sample budget (SAMPLES target;
        # a sentinel < 0 means "take all whole batches", i.e. REPEATS / no subset).
        # When unset every item is one group with a take-all budget, so the result
        # is plain per-bucket drop-last -- upstream behavior.
        self.group_in_name = group_in_name
        self.budget_in_name = budget_in_name

        self.index_list = []

    def length(self) -> int:
        return len(self.index_list)

    def get_inputs(self) -> list[str]:
        inputs = [self.resolution_in_name] + self.names
        for optional in (self.keep_in_name, self.repeat_in_name, self.group_in_name, self.budget_in_name):
            if optional is not None:
                inputs.append(optional)
        return inputs

    def get_outputs(self) -> list[str]:
        return self.names

    def __group_of(self, variation: int, index: int):
        if self.group_in_name is None:
            return 0
        return self._get_previous_item(variation, self.group_in_name, index)

    def __budget_of(self, variation: int, index: int) -> int | None:
        if self.budget_in_name is None:
            return None
        budget = self._get_previous_item(variation, self.budget_in_name, index)
        if budget is None or budget < 0:
            return None
        return int(budget)

    def __cells(self, variation: int):
        """Group the post-tier population into ``(group, bucket) -> [in_index]``
        cells (drop ``keep=False``, expand ``repeat>1``), and collect each group's
        sample budget."""
        cells: dict = {}
        budgets: dict = {}
        for index in range(cast(int, self._get_previous_length(self.resolution_in_name))):
            if self.keep_in_name is not None and \
                    not self._get_previous_item(variation, self.keep_in_name, index):
                continue
            bucket = self._get_previous_item(variation, self.resolution_in_name, index)
            group = self.__group_of(variation, index)
            if group not in budgets:
                budgets[group] = self.__budget_of(variation, index)
            repeat = 1
            if self.repeat_in_name is not None:
                repeat = max(1, cast(int, self._get_previous_item(variation, self.repeat_in_name, index)))
            cell = cells.setdefault((group, bucket), [])
            cell.extend([index] * repeat)
        return cells, budgets

    def start(self, variation: int):
        cells, budgets = self.__cells(variation)
        self.index_list = compose_batch_index_list(cells, budgets, self.batch_size, self._get_rand(variation))

    def get_item(self, index: int, requested_name: str = None) -> dict:
        index = self.index_list[index]

        item = {}

        for name in self.names:
            item[name] = self._get_previous_item(self.current_variation, name, index)

        return item
