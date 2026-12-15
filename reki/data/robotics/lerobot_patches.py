# Parts adapted from LeRobot (github.com/huggingface/lerobot @ aa9cc9bd43e9eba92a32aaadde2a09c90b5836cf),
# src/lerobot/datasets/dataset_reader.py: changed to stat each video file once. Copyright 2024 The
# HuggingFace Inc. team. Licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). See NOTICE.
"""Patches to the pinned LeRobot, installed by ``install_lerobot_patches()`` before a
``LeRobotDataset`` is built (``lerobot_io.load_lerobot_dir``).

1. A decoder cache of 8 videos instead of LeRobot's 100, to bound the open decoders and file
   handles of each data-loader worker. torchcodec failures raise ``VideoDecodeError``.
2. One stat per video file. ``DatasetReader._check_cached_episodes_sufficient`` runs inside
   every ``LeRobotDataset(...)`` and stats one path per episode and video key. v3.0 packs many
   episodes into each mp4, so most of these paths repeat. The replacement stats each video
   file once. It returns the same result and raises the same IndexError, in LeRobot's episode
   order.

``thread_safe_tqdm_lock`` is a third, scoped patch for building leaves in threads.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any

import torch

logger = logging.getLogger(__name__)

_installed = False


class VideoDecodeError(OSError):
    """torchcodec could not open or decode a video file (corrupt or truncated). torchcodec
    raises a bare RuntimeError; this type lets the dataset retry only decode failures."""


original_video_check: Any = None
"""LeRobot's ``_check_cached_episodes_sufficient``, kept by ``install_lerobot_patches``."""


def install_lerobot_patches() -> None:
    """Install the smaller decoder cache and the deduplicated video check. Idempotent."""
    global _installed, original_video_check
    if _installed:
        return
    import lerobot.datasets.video_utils as vu
    from lerobot.datasets.dataset_reader import DatasetReader

    vu._default_decoder_cache = vu.VideoDecoderCache(max_size=8)
    vu.decode_video_frames_torchcodec = _raising_video_decode_error(
        vu.decode_video_frames_torchcodec
    )
    original_video_check = DatasetReader._check_cached_episodes_sufficient
    DatasetReader._check_cached_episodes_sufficient = dedup_video_check  # type: ignore[method-assign]
    _installed = True
    logger.info("Installed the LeRobot patches (decoder cache, deduplicated video check).")


def _raising_video_decode_error(decode: Any) -> Any:
    """``decode`` with torchcodec's RuntimeError raised as ``VideoDecodeError``."""

    def wrapped(video_path: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
        try:
            return decode(video_path, *args, **kwargs)
        except RuntimeError as e:
            raise VideoDecodeError(f"torchcodec could not decode {video_path}: {e}") from e

    return wrapped


@contextlib.contextmanager
def thread_safe_tqdm_lock() -> Iterator[None]:
    """Make ``tqdm.contrib.concurrent.thread_map`` (huggingface_hub's snapshot download, inside
    ``LeRobotDataset``) safe to call from several threads at once.

    Its ``ensure_lock`` deletes ``tqdm._lock`` on exit when it created it, and a concurrent
    ``tqdm.__init__`` that finds no class-level lock crashes. The replacement never deletes it.
    """
    import tqdm.contrib.concurrent as tcc
    import tqdm.std

    if not hasattr(tqdm.std.tqdm, "_lock"):
        tqdm.std.tqdm.get_lock()

    @contextlib.contextmanager
    def ensure_lock(tqdm_class: type, lock_name: str = "") -> Iterator[object]:
        old = getattr(tqdm_class, "_lock", None)
        lock = old or tqdm_class.get_lock()  # type: ignore[attr-defined]
        lock = getattr(lock, lock_name, lock)
        tqdm_class.set_lock(lock)  # type: ignore[attr-defined]
        try:
            yield lock
        finally:
            if old is not None:
                tqdm_class.set_lock(old)  # type: ignore[attr-defined]

    original = tcc.ensure_lock  # type: ignore[attr-defined]
    tcc.ensure_lock = ensure_lock  # type: ignore[assignment]
    try:
        yield
    finally:
        tcc.ensure_lock = original  # type: ignore[attr-defined]


def dedup_video_check(self: Any) -> bool:
    """LeRobot's ``_check_cached_episodes_sufficient``, checking each shared video file once:
    whether the requested episodes and their video files are cached."""
    from lerobot.datasets.io_utils import load_episodes

    if self.hf_dataset is None or len(self.hf_dataset) == 0:
        return False

    available_episodes = {
        ep_idx.item() if isinstance(ep_idx, torch.Tensor) else ep_idx
        for ep_idx in self.hf_dataset.unique("episode_index")
    }
    if self.episodes is None:
        requested_episodes = set(range(self._meta.total_episodes))
    else:
        requested_episodes = set(self.episodes)
    if not requested_episodes.issubset(available_episodes):
        return False

    meta = self._meta
    if len(meta.video_keys) > 0 and requested_episodes:
        if meta.episodes is None:
            meta.episodes = load_episodes(meta.root)
        n_eps = len(meta.episodes)
        chunks = {k: list(meta.episodes[f"videos/{k}/chunk_index"]) for k in meta.video_keys}
        files = {k: list(meta.episodes[f"videos/{k}/file_index"]) for k in meta.video_keys}
        checked: set[str] = set()
        for ep_idx in requested_episodes:
            if ep_idx >= n_eps:
                raise IndexError(f"Episode index {ep_idx} out of range. Episodes: {n_eps}")
            for vid_key in meta.video_keys:
                fpath = meta.video_path.format(
                    video_key=vid_key,
                    chunk_index=chunks[vid_key][ep_idx],
                    file_index=files[vid_key][ep_idx],
                )
                if fpath in checked:
                    continue
                if not (self.root / fpath).exists():
                    return False
                checked.add(fpath)

    return True
