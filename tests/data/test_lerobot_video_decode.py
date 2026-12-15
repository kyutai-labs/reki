"""LeRobot still decodes videos to uint8 with the reki patches installed."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
import torch

from reki.data.robotics import lerobot_patches as patch

pytestmark = pytest.mark.cpu

FPS = 10


def _write_video(path: Path, n_frames: int = 4) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 32, 24, "yuv420p"
        for i in range(n_frames):
            img = np.full((24, 32, 3), 40 * i, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")))
        container.mux(stream.encode())


def test_patched_lerobot_decodes_uint8(tmp_path: Path) -> None:
    import lerobot.datasets.video_utils as vu

    patch.install_lerobot_patches()
    path = tmp_path / "v.mp4"
    _write_video(path)
    frames = vu.decode_video_frames(path, [0.0, 0.2], 1 / FPS / 2, "torchcodec", return_uint8=True)
    assert frames.dtype == torch.uint8
    assert tuple(frames.shape) == (2, 3, 24, 32)
    assert vu._default_decoder_cache.max_size == 8
