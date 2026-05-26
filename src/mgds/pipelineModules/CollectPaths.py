import os
from typing import Any, cast

from tqdm import tqdm

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule


class CollectPaths(
    PipelineModule,
    RandomAccessPipelineModule,
):
    def __init__(
            self,
            concept_in_name: str, path_in_name: str, include_subdirectories_in_name: str, enabled_in_name: str,
            path_out_name: str, concept_out_name: str,
            extensions: list[str], include_postfix: list[str] | None, exclude_postfix: list[str],
    ):
        super(CollectPaths, self).__init__()

        self.concept_in_name = concept_in_name
        self.path_in_name = path_in_name
        self.include_subdirectories_in_name = include_subdirectories_in_name
        self.enabled_in_name = enabled_in_name

        self.path_out_name = path_out_name
        self.concept_out_name = concept_out_name

        self.extensions = [extension.lower() for extension in extensions]
        self.include_postfix = include_postfix
        self.exclude_postfix = exclude_postfix

        self.paths = []
        self.concepts = []

    def length(self) -> int:
        return len(self.paths)

    def get_inputs(self) -> list[str]:
        return [self.concept_in_name]

    def get_outputs(self) -> list[str]:
        return [self.path_out_name, self.concept_out_name]

    def __iter_files(self, path: str, include_subdirectories: bool):
        if include_subdirectories:
            for root, dir_names, file_names in os.walk(path):
                dir_names[:] = [dir_name for dir_name in dir_names if not dir_name.startswith('.')]
                for file_name in file_names:
                    yield os.path.join(root, file_name)
            return

        for file_name in os.listdir(path):
            full_path = os.path.join(path, file_name)
            if os.path.isfile(full_path):
                yield full_path

    def start(self, variation: int):
        concept_count = cast(int, self._get_previous_length(self.concept_in_name))
        with tqdm(total=concept_count, desc='enumerating concepts', unit='concept') as concept_bar:
            for in_index in range(concept_count):
                concept = cast(dict[str, Any], self._get_previous_item(variation, self.concept_in_name, in_index))
                enabled = concept[self.enabled_in_name]
                if enabled:
                    include_subdirectories = bool(self._get_previous_item(variation, self.include_subdirectories_in_name, in_index))
                    path = cast(str, concept[self.path_in_name])
                    concept_label = concept.get('name') or os.path.basename(path.rstrip('/\\')) or path

                    file_names = []
                    with tqdm(desc=f"scanning {concept_label}", unit='files', leave=False, smoothing=0.1) as file_bar:
                        for file_name in self.__iter_files(path, include_subdirectories):
                            file_bar.update(1)
                            file_names.append(file_name)

                    file_names = sorted(file_names)
                    file_names = list(filter(lambda name: os.path.splitext(name)[1].lower() in self.extensions, file_names))

                    if self.include_postfix:
                        include_postfix = cast(list[str], self.include_postfix)
                        file_names = list(filter(
                            lambda name: any(os.path.splitext(name)[0].endswith(postfix) for postfix in include_postfix),
                            file_names))

                    if self.exclude_postfix:
                        file_names = list(filter(lambda name: not any(
                            os.path.splitext(name)[0].endswith(postfix) for postfix in self.exclude_postfix), file_names))

                    print(f"[CollectPaths] {concept_label}: discovered {len(file_names)} matching files")
                    self.paths.extend(file_names)
                    self.concepts.extend([concept] * len(file_names))

                concept_bar.update(1)

    def get_item(self, variation: int, index: int, requested_name: str | None = None) -> dict:
        #note: index is not the same index as the index in previous nodes
        return {
            self.path_out_name: self.paths[index],
            self.concept_out_name: self.concepts[index],
        }
