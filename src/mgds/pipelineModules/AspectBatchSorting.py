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
    ):
        super(AspectBatchSorting, self).__init__()
        self.resolution_in_name = resolution_in_name
        self.names = names
        self.batch_size = batch_size
        # Optional population-rebalancing tags from AspectBucketing. When unset,
        # behavior is identical to upstream (no skips, no duplication).
        self.keep_in_name = keep_in_name
        self.repeat_in_name = repeat_in_name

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

        # generate a shuffled list of batches in the format (resolution, batch index within resolution)
        batches = []
        for bucket_key in bucket_dict.keys():
            batch_count = int(len(bucket_dict[bucket_key]) / self.batch_size)
            batches.extend((bucket_key, i) for i in range(batch_count))
        rand.shuffle(batches)

        # for each bucket, generate a shuffled list of samples
        for bucket_key, bucket in bucket_dict.items():
            rand.shuffle(bucket)

        # drop images for full buckets
        for bucket_key in bucket_dict.keys():
            samples = bucket_dict[bucket_key]
            samples_to_drop = len(samples) % self.batch_size
            for i in range(samples_to_drop):
                # print('dropping sample from bucket ' + str(bucket_key))
                samples.pop()

        # calculate the order of samples
        index_list = []
        for bucket_key, bucket_index in batches:
            for i in range(bucket_index * self.batch_size, (bucket_index + 1) * self.batch_size):
                index_list.append(bucket_dict[bucket_key][i])

        # print(bucket_dict)
        # print(index_list)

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
