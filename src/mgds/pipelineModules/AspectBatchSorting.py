from typing import cast

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.SingleVariationRandomAccessPipelineModule import SingleVariationRandomAccessPipelineModule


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
            fill_partial_buckets: bool = False,
    ):
        super(AspectBatchSorting, self).__init__()
        self.resolution_in_name = resolution_in_name
        self.names = names
        self.batch_size = batch_size
        # Optional population-rebalancing tags from AspectBucketing. When unset,
        # behavior is identical to upstream (no skips, no duplication).
        self.keep_in_name = keep_in_name
        self.repeat_in_name = repeat_in_name
        # When True, a bucket's trailing partial batch is padded up to batch_size by
        # repeating randomly chosen members instead of being dropped. This makes the
        # fill happen on the *realized* per-epoch population (after upstream balancing
        # may have resampled a subset), which a once-at-setup rebalance plan cannot
        # guarantee. Default False preserves upstream drop-last behavior exactly.
        self.fill_partial_buckets = fill_partial_buckets

        self.bucket_dict = {}
        self.index_list = []

    def length(self) -> int:
        return len(self.index_list)

    def get_inputs(self) -> list[str]:
        inputs = [self.resolution_in_name] + self.names
        if self.keep_in_name is not None:
            inputs.append(self.keep_in_name)
        if self.repeat_in_name is not None:
            inputs.append(self.repeat_in_name)
        return inputs

    def get_outputs(self) -> list[str]:
        return self.names

    def __shuffle(self) -> list[int]:
        rand = self._get_rand(self.current_variation)

        bucket_dict = {key: value.copy() for (key, value) in self.bucket_dict.items()}

        # shuffle the samples within each bucket
        for bucket in bucket_dict.values():
            rand.shuffle(bucket)

        # reconcile each bucket to a whole number of batches. By default the trailing
        # partial batch is dropped (upstream drop-last). With fill_partial_buckets, a
        # non-empty partial batch is instead padded up to batch_size by repeating
        # randomly chosen members, so a sparse bucket still trains every epoch rather
        # than being silently discarded -- the fill is applied to the realized
        # per-epoch population, which a once-at-setup plan cannot guarantee.
        for bucket in bucket_dict.values():
            remainder = len(bucket) % self.batch_size
            if remainder == 0:
                continue
            if self.fill_partial_buckets and bucket:
                bucket.extend(rand.choices(bucket, k=self.batch_size - remainder))
            else:
                del bucket[len(bucket) - remainder:]

        # generate a shuffled list of batches over the reconciled buckets, in the
        # format (resolution, batch index within resolution)
        batches = []
        for bucket_key, bucket in bucket_dict.items():
            for i in range(len(bucket) // self.batch_size):
                batches.append((bucket_key, i))
        rand.shuffle(batches)

        # flatten into the final per-sample order
        index_list = []
        for bucket_key, bucket_index in batches:
            start = bucket_index * self.batch_size
            index_list.extend(bucket_dict[bucket_key][start:start + self.batch_size])

        return index_list

    def __sort_resolutions(self, variation: int):
        # sort samples into dict of lists, with key = resolution. Items tagged
        # keep=False (drop) are skipped; items tagged repeat>1 are appended that
        # many times (identical oversampling) so the rung reaches a full batch.
        self.bucket_dict = {}
        for index in range(self._get_previous_length(self.resolution_in_name)):
            if self.keep_in_name is not None and \
                    not self._get_previous_item(self.current_variation, self.keep_in_name, index):
                continue

            resolution = self._get_previous_item(self.current_variation, self.resolution_in_name, index)

            repeat = 1
            if self.repeat_in_name is not None:
                repeat = max(1, cast(int, self._get_previous_item(self.current_variation, self.repeat_in_name, index)))

            bucket = self.bucket_dict.setdefault(resolution, [])
            bucket.extend([index] * repeat)

    def start(self, variation: int):
        self.__sort_resolutions(variation)

        self.index_list = self.__shuffle()

    def get_item(self, index: int, requested_name: str = None) -> dict:
        index = self.index_list[index]

        item = {}

        for name in self.names:
            item[name] = self._get_previous_item(self.current_variation, name, index)

        return item
