"""Read an image's EXIF-corrected aspect ratio (height/width) from its file header.

Pure and dependency-light (PIL only, no pipeline coupling), so both the training
pipeline (``AspectBucketRebalance``) and external predictors (the rehearsal
anatomy) share one reader and can never disagree on an image's aspect.
"""

from __future__ import annotations

import os

from PIL import Image

# EXIF orientation tag; values 5..8 are 90/270-degree rotations that swap W and H.
_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_SWAP_ORIENTATIONS = frozenset({5, 6, 7, 8})


def read_image_aspect(path: str, image_extensions: set[str]) -> float | None:
    """EXIF-corrected ``height / width`` read from the file header, or ``None``.

    Returns ``None`` for non-image extensions and unreadable files; such rows are
    excluded from rebalancing / prediction and pass through untouched. The header
    read is cheap (no full decode). ``image_extensions`` must be lowercase.
    """
    if os.path.splitext(path)[1].lower() not in image_extensions:
        return None
    try:
        with Image.open(path) as img:
            width, height = img.size
            orientation = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
        if orientation in _EXIF_SWAP_ORIENTATIONS:
            width, height = height, width
        if width <= 0 or height <= 0:
            return None
        return height / width
    except Exception:  # noqa: BLE001 -- a bad file simply opts out of rebalancing
        return None
