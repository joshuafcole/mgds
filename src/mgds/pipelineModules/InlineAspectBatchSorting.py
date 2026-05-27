from typing import cast

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.SerialPipelineModule import SerialPipelineModule
from mgds.util.bucketRebalancing import compose_batch_index_list


class InlineAspectBatchSorting(
    PipelineModule,
    SerialPipelineModule,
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
        super(InlineAspectBatchSorting, self).__init__()
        self.resolution_in_name = resolution_in_name
        self.names = names
        self.batch_size = batch_size
        # Optional population-rebalancing tags from AspectBucketing. When unset,
        # behavior is identical to upstream (no skips, no duplication).
        self.keep_in_name = keep_in_name
        self.repeat_in_name = repeat_in_name
        # Optional balancing inputs for bucket-aware whole-batch selection (see
        # AspectBatchSorting): a per-item balancing-group id and a per-item sample
        # budget (sentinel < 0 means "take all whole batches"). Unset => one group,
        # take-all => plain per-bucket drop-last (upstream behavior).
        self.group_in_name = group_in_name
        self.budget_in_name = budget_in_name

        self.bucket_dict = {}
        self.in_index_list = []
        self.next_in_cache_index = 0
        self.current_resolution = None
        self.__has_next = False

    def approximate_length(self) -> int:
        return len(self.in_index_list)

    def has_next(self) -> bool:
        return self.__has_next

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
        cells (drop ``keep=False``, expand ``repeat>1``) + each group's budget."""
        cells: dict = {}
        budgets: dict = {}
        for index in range(cast(int, self._get_previous_length(self.resolution_in_name))):
            if self.keep_in_name is not None and \
                    not self._get_previous_item(variation, self.keep_in_name, index):
                continue
            resolution = self._get_previous_item(variation, self.resolution_in_name, index)
            group = self.__group_of(variation, index)
            if group not in budgets:
                budgets[group] = self.__budget_of(variation, index)
            repeat = 1
            if self.repeat_in_name is not None:
                repeat = max(1, cast(int, self._get_previous_item(variation, self.repeat_in_name, index)))
            cell = cells.setdefault((group, resolution), [])
            cell.extend([index] * repeat)
        return cells, budgets

    def __fill_cache(self):
        """
        Fills the internal cache until one bucket is full and ready to emit.

        ``in_index_list`` is already a flat sequence of whole batches (one bucket
        per batch_size run -- see compose_batch_index_list), so a bucket reaches
        batch_size exactly on a batch boundary and the stream exhausts with no
        partial left over: no drop-last, no fill needed.
        """

        if self.current_resolution is not None:
            return

        while self.next_in_cache_index < len(self.in_index_list):
            in_index = self.in_index_list[self.next_in_cache_index]
            self.next_in_cache_index += 1

            item = {}
            for name in self.names:
                item[name] = self._get_previous_item(self.current_variation, name, in_index)

            if self.resolution_in_name in item:
                resolution = item[self.resolution_in_name]
            else:
                resolution = self._get_previous_item(self.current_variation, self.resolution_in_name, in_index)

            if resolution not in self.bucket_dict:
                self.bucket_dict[resolution] = []

            self.bucket_dict[resolution].append(item)

            if len(self.bucket_dict[resolution]) == self.batch_size:
                self.current_resolution = resolution
                self.__has_next = True
                return

        # input exhausted on a batch boundary -> nothing partial remains
        self.__has_next = False

    def start(self, variation: int, start_index: int):
        self.bucket_dict = {}
        cells, budgets = self.__cells(variation)
        self.in_index_list = compose_batch_index_list(cells, budgets, self.batch_size, self._get_rand(variation))
        self.next_in_cache_index = start_index
        self.current_resolution = None
        self.__fill_cache()

    def get_next_item(self) -> dict:
        bucket = self.bucket_dict[self.current_resolution]
        item = bucket.pop(0)
        if len(bucket) == 0:
            self.current_resolution = None
            self.__fill_cache()

        return item
