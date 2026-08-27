import concurrent
import hashlib
import json
import math
import os
import time
from typing import Any, Callable

import torch
from tqdm import tqdm

from mgds.perf_probe import perf
from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.SingleVariationRandomAccessPipelineModule import SingleVariationRandomAccessPipelineModule


class DiskCache(
    PipelineModule,
    SingleVariationRandomAccessPipelineModule,
):
    def __init__(
            self,
            cache_dir: str,
            split_names: list[str] | None = None,
            aggregate_names: list[str] | None = None,
            variations_in_name: str | None = None,
            balancing_in_name: str | None = None,
            balancing_strategy_in_name: str | None = None,
            variations_group_in_name: str | list[str] | None = None,
            group_enabled_in_name: str | None = None,
            before_cache_fun: Callable[[], None] | None = None,
            cache_label: str | None = None,
    ):
        super(DiskCache, self).__init__()
        self.cache_dir = cache_dir

        self.split_names = [] if split_names is None else split_names
        self.aggregate_names = [] if aggregate_names is None else aggregate_names

        self.variations_in_name = variations_in_name
        self.balancing_in_name = balancing_in_name
        self.balancing_strategy_in_name = balancing_strategy_in_name
        self.variations_group_in_names = \
            [variations_group_in_name] if isinstance(variations_group_in_name, str) else variations_group_in_name

        self.group_enabled_in_name = group_enabled_in_name

        self.before_cache_fun = (lambda: None) if before_cache_fun is None else before_cache_fun
        # Names this cache in its progress bar. A pipeline builds several caches
        # (latents, text embeddings, ...) and an unlabeled 'caching' bar gives no
        # clue which one is running, or how many are still to come.
        self.cache_label = cache_label or 'cache'

        self.group_variations = {}
        self.group_indices = {}
        self.group_output_samples = {}
        self.variations_initialized = False

    def length(self) -> int:
        if not self.variations_initialized:
            name = self.split_names[0] if len(self.split_names) > 0 else self.aggregate_names[0]
            return self._get_previous_length(name)
        else:
            return sum(x for x in self.group_output_samples.values())

    def get_inputs(self) -> list[str]:
        return self.split_names + self.aggregate_names \
            + [self.variations_in_name] if self.variations_in_name else [] \
            + [self.balancing_in_name] if self.variations_in_name else [] \
            + [self.balancing_strategy_in_name] if self.variations_in_name else [] \
            + self.variations_group_in_names if self.variations_in_name else [] \
            + [self.group_enabled_in_name] if self.variations_in_name else []

    def get_outputs(self) -> list[str]:
        return self.split_names + self.aggregate_names

    def __string_key(self, data: list[Any]) -> str:
        json_data = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(',', ':'), indent=None)
        return hashlib.sha256(json_data.encode('utf-8')).hexdigest()

    def __init_variations(self):
        """
        Prepares variations before caching starts. Each index is sorted into a group.

        Data is written into three variables.
            self.group_variations, mapping group keys to the number of variations of that group
            self.group_indices, mapping group keys to a list of input indices contained in the group
            self.group_output_samples, mapping group keys to the number of indices in the cache output for each group
        """
        if self.variations_in_name is not None:
            group_variations = {}
            group_indices = {}
            group_balancing = {}
            group_balancing_strategy = {}

            for in_index in range(self._get_previous_length(self.variations_in_name)):
                if self.group_enabled_in_name and not self._get_previous_item(0, self.group_enabled_in_name, in_index):
                    continue

                variations = self._get_previous_item(0, self.variations_in_name, in_index)
                balancing = self._get_previous_item(0, self.balancing_in_name, in_index)
                balancing_strategy = self._get_previous_item(0, self.balancing_strategy_in_name, in_index)
                group_key = self.__string_key(
                    [self._get_previous_item(0, name, in_index) for name in self.variations_group_in_names]
                )

                if group_key not in group_variations:
                    group_variations[group_key] = variations

                if group_key not in group_indices:
                    group_indices[group_key] = []
                group_indices[group_key].append(in_index)

                if group_key not in group_balancing:
                    group_balancing[group_key] = balancing

                if group_key not in group_balancing_strategy:
                    group_balancing_strategy[group_key] = balancing_strategy

            group_output_samples = {}
            for group_key, balancing in group_balancing.items():
                balancing_strategy = group_balancing_strategy[group_key]
                if balancing_strategy == 'REPEATS':
                    group_output_samples[group_key] = int(math.floor(len(group_indices[group_key]) * balancing))
                if balancing_strategy == 'SAMPLES':
                    # Emit the full population so the batch sorter can perform the
                    # bucket-aware whole-batch SAMPLES draw (see VariationSorting /
                    # AspectBatchSorting). The per-epoch subset is no longer taken
                    # here; the cache already stores the full population, so only its
                    # output windowing changes.
                    group_output_samples[group_key] = len(group_indices[group_key])
        else:
            first_previous_name = self.split_names[0] if len(self.split_names) > 0 else self.aggregate_names[0]

            group_variations = {'': 1}
            group_indices = {'': [in_index for in_index in range(self._get_previous_length(first_previous_name))]}
            group_output_samples = {'': len(group_indices[''])}

        self.aggregate_cache = {}

        self.group_variations = group_variations
        self.group_indices = group_indices
        self.group_output_samples = group_output_samples

        self.variations_initialized = True

    def __get_cache_dir(self, group_key: str, in_variation: int) -> str:
        variations = self.group_variations[group_key]
        return os.path.join(self.cache_dir, group_key, "variation-" + str(in_variation % variations))

    def __load_cached_aggregate(self, group_key: str, in_variation: int) -> list | None:
        """The cached ``aggregate.pt`` for a group/variation, or ``None`` when the
        cache is absent, unreadable, or **stale** -- i.e. when it must be rebuilt.

        Staleness here means one thing: length. ``aggregate.pt`` is a positional
        list with one entry per row of ``group_indices``, and nothing on disk
        records how many rows it was built from. Reuse it after the concept's
        population changed (an image added to or removed from the concept dir) and
        ``get_item`` indexes past its end -- an ``IndexError`` raised deep in the
        dataloader, one module and many frames away from the actual cause. Checking
        the length here turns that crash into a rebuild.

        This cannot catch a *same-length* change (an edited image, a reworded
        caption): identical row counts produce an identical-length aggregate. That
        dimension belongs to whoever owns the cache directory, by segregating it per
        dataset identity. The two are complementary, not alternatives: such a salt
        separates changed *content*, this check catches a changed *population* under
        an unchanged salt.

        A rebuild overwrites entries ``0..N-1``; higher-numbered split files left by
        a longer previous build are never indexed again (``aggregate.pt`` is the sole
        authority on length), so they are inert -- wasted bytes, not wrong tensors.
        """
        cache_dir = self.__get_cache_dir(group_key, in_variation)
        if not os.path.isdir(cache_dir):
            return None

        aggregate_path = os.path.join(cache_dir, 'aggregate.pt')
        if not os.path.isfile(aggregate_path):
            return None

        try:
            aggregate = torch.load(
                os.path.realpath(aggregate_path), weights_only=False, map_location=self.pipeline.device)
        except Exception:  # noqa: BLE001 - truncated/corrupt/unpicklable cache: rebuild rather than die
            return None

        expected = len(self.group_indices[group_key])
        if not isinstance(aggregate, list) or len(aggregate) != expected:
            print(
                f"[DiskCache] discarding stale cache: {cache_dir} holds "
                f"{len(aggregate) if isinstance(aggregate, list) else '?'} items, "
                f"the concept now has {expected} -- re-caching"
            )
            return None

        return aggregate

    def __clone_for_cache(self, x: Any):
        if isinstance(x, torch.Tensor):
            return x.clone()
        return x

    def __refresh_cache(self, out_variation: int):
        if not self.variations_initialized:
            self.__init_variations()

        self.aggregate_cache = {}
        for group_key, variations in self.group_variations.items():
            self.aggregate_cache[group_key] = [None for _ in range(variations)]

        before_cache_fun_called = False
        total_groups = len(self.group_variations)
        for group_number, group_key in enumerate(self.group_variations.keys(), start=1):
            start_index = self.group_output_samples[group_key] * out_variation
            end_index = self.group_output_samples[group_key] * (out_variation + 1) - 1

            start_variation = start_index // len(self.group_indices[group_key])
            end_variation = end_index // len(self.group_indices[group_key])

            variations = self.group_variations[group_key]
            for in_variation in [(x % variations) for x in range(start_variation, end_variation + 1, 1)]:
                if self.aggregate_cache[group_key][in_variation] is not None:
                    continue  # already validated or built in an earlier pass

                cache_dir = self.__get_cache_dir(group_key, in_variation)
                cached = self.__load_cached_aggregate(group_key, in_variation)
                if cached is None:
                    if not before_cache_fun_called and self.before_cache_fun is not None:
                        before_cache_fun_called = True
                        self.before_cache_fun()

                    os.makedirs(cache_dir, exist_ok=True)

                    size = len(self.group_indices[group_key])
                    aggregate_cache = [None]*size

                    print(
                        f'[DiskCache] caching {self.cache_label}: '
                        f'group {group_number}/{total_groups}, '
                        f'variation {in_variation + 1}/{variations}, {size} items'
                    )

                    # Guarded at the call site for the same reason as EncodeVAE's hook:
                    # this fires once per (group, variation) rebuild, not per item, so the
                    # unconditional cost is already tiny -- but "zero when disabled" should
                    # be true by construction, not just true in practice.
                    __cache_t0 = time.perf_counter() if perf.enabled else None
                    with tqdm(total=size, smoothing=0.1, desc=f'caching {self.cache_label}') as bar:
                        def fn(group_index, in_index, in_variation, current_device):
                            #preserve current device for multi-GPU, which is thread-local in torch:
                            if torch.cuda.is_available() and current_device is not None:
                                torch.cuda.set_device(current_device)

                            split_item = {}
                            aggregate_item = {}

                            with torch.no_grad():
                                for name in self.split_names:
                                    split_item[name] = self.__clone_for_cache(self._get_previous_item(in_variation, name, in_index))
                                for name in self.aggregate_names:
                                    aggregate_item[name] = self.__clone_for_cache(self._get_previous_item(in_variation, name, in_index))

                            torch.save(split_item, os.path.realpath(os.path.join(cache_dir, str(group_index) + '.pt')))
                            aggregate_cache[group_index] = aggregate_item

                        current_device = torch.cuda.current_device() if torch.cuda.is_available() else None

                        fs = (self._state.executor.submit(
                            fn, group_index, in_index, in_variation, current_device)
                              for (group_index, in_index)
                              in enumerate(self.group_indices[group_key]))
                        for i, f in enumerate(concurrent.futures.as_completed(fs)):
                            try:
                                f.result()
                            except:
                                self._state.executor.shutdown(
                                    wait=True, cancel_futures=True)
                                raise
                            if i % 250 == 0:
                                self._torch_gc()
                            bar.update(1)

                    torch.save(aggregate_cache, os.path.realpath(os.path.join(cache_dir, 'aggregate.pt')))
                    if perf.enabled:
                        perf.cache_variation(
                            self.cache_label, group_number, in_variation, size,
                            time.perf_counter() - __cache_t0,
                        )

                    # Read back rather than keeping the in-memory build buffer: the
                    # round-trip is what normalizes every entry onto pipeline.device.
                    cached = torch.load(
                        os.path.realpath(os.path.join(cache_dir, 'aggregate.pt')),
                        weights_only=False, map_location=self.pipeline.device)

                self.aggregate_cache[group_key][in_variation] = cached

    def __get_input_index(self, out_variation: int, out_index: int) -> tuple[str, int, int, int]:
        offset = 0
        for group_key, group_output_samples in self.group_output_samples.items():
            if out_index >= group_output_samples + offset:
                offset += group_output_samples
                continue

            variations = self.group_variations[group_key]
            local_index = (out_index - offset) + (out_variation * self.group_output_samples[group_key])
            in_variation = (local_index // len(self.group_indices[group_key])) % variations
            group_index = local_index % len(self.group_indices[group_key])
            in_index = self.group_indices[group_key][group_index]

            return group_key, in_variation, group_index, in_index

    def start(self, out_variation: int):
        self.__refresh_cache(out_variation)

    def get_item(self, index: int, requested_name: str = None) -> dict:
        item = {}

        group_key, in_variation, group_index, in_index = self.__get_input_index(self.current_variation, index)

        aggregate_item = self.aggregate_cache[group_key][in_variation][group_index]

        if requested_name in self.aggregate_names:
            for name in self.aggregate_names:
                item[name] = aggregate_item[name]

        elif requested_name in self.split_names:
            cache_path = os.path.join(self.__get_cache_dir(group_key, in_variation), str(group_index) + '.pt')
            split_item = torch.load(os.path.realpath(cache_path), weights_only=False, map_location=self.pipeline.device)

            for name in self.split_names:
                item[name] = split_item[name]

        return item
