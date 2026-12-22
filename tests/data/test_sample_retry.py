"""After a failed read (decode / I/O error or no usable camera), the next index is drawn from the
training mix; any other error is raised with its dataset name."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from av.error import InvalidDataError
from conftest import QWEN
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage

pytestmark = pytest.mark.cpu


def _combined(leaf: Callable[..., Path], monkeypatch: pytest.MonkeyPatch) -> Any:
    from reki.data.robotics.factory import VALIDATION_SETTINGS, make_combined_dataset
    from reki.policy.train_config import TrainConfig
    from reki.vlm.qwen3_5.preprocessor import Qwen3_5Preprocessor

    leaf("libero", n_episodes=2, n_frames=10)
    monkeypatch.setattr(Qwen3_5Preprocessor, "from_pretrained", lambda *a, **k: None)
    cfg = TrainConfig(
        dataset="libero", vlm_model_id=QWEN, steps=1, batch_size=1, **VALIDATION_SETTINGS
    )
    return make_combined_dataset(cfg)[0]


@pytest.mark.parametrize(
    "error",
    [
        OSError("network filesystem read error"),
        InvalidDataError(1094995529, "Invalid data found when processing input"),
    ],
)
def test_decode_error_is_retried(
    error: Exception, tiny_lerobot_leaf: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _combined(tiny_lerobot_leaf, monkeypatch)
    calls: list[int] = []

    def inner(idx: int) -> dict[str, Any]:
        calls.append(idx)
        if len(calls) == 1:
            raise error
        return {"idx": idx}

    monkeypatch.setattr(ds, "_getitem_inner", inner)
    assert ds[3] == {"idx": calls[1]} and len(calls) == 2


def _two_leaves(
    leaf: Callable[..., Path], monkeypatch: pytest.MonkeyPatch, weights: dict[str, float]
) -> Any:
    """libero (leaf A, 20 frames) and robotwin2_clean (leaf B, 20 frames), mixed with ``weights``.
    An OSError is raised for the odd rows of A."""
    from reki.data.robotics.factory import VALIDATION_SETTINGS, make_combined_dataset
    from reki.policy.train_config import TrainConfig
    from reki.vlm.qwen3_5.preprocessor import Qwen3_5Preprocessor

    leaf("libero", n_episodes=2, n_frames=10)
    leaf("robotwin2_clean", n_episodes=2, n_frames=10)
    monkeypatch.setattr(Qwen3_5Preprocessor, "from_pretrained", lambda *a, **k: None)
    cfg = TrainConfig(
        dataset="libero,robotwin2_clean",
        dataset_weighting="manual",
        weight_overrides=weights,
        vlm_model_id=QWEN,
        steps=1,
        batch_size=1,
        **VALIDATION_SETTINGS,
    )
    ds = make_combined_dataset(cfg)[0]

    def inner(idx: int) -> dict[str, Any]:
        if idx < 20 and idx % 2:
            raise OSError("network filesystem read error")
        return {"idx": idx}

    monkeypatch.setattr(ds, "_getitem_inner", inner)
    return ds


def test_zero_weight_leaf_is_never_read(
    tiny_lerobot_leaf: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_leaves(tiny_lerobot_leaf, monkeypatch, {"robotwin2_clean": 0.0})
    random.seed(0)
    assert all(ds[i]["idx"] < 20 for i in range(1, 20, 2) for _ in range(20))


def test_mix_ratios_after_failed_reads(
    tiny_lerobot_leaf: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reads of the odd rows of A fail. With rejection sampling, the share of A is
    0.8 * 0.5 / (0.8 * 0.5 + 0.2) = 2/3."""
    from reki.data.robotics.sampling import RatioSampler

    ds = _two_leaves(tiny_lerobot_leaf, monkeypatch, {"libero": 4.0})
    random.seed(0)
    n = 6000
    counts = Counter(ds[i]["idx"] < 20 for i in RatioSampler([20, 20], [0.8, 0.2], n))
    assert abs(counts[True] / n - 2 / 3) < 0.02


def test_warning_after_20_failed_reads_from_one_leaf(
    tiny_lerobot_leaf: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from reki.data.robotics.combined_dataset import _SkipSampleError

    ds = _two_leaves(tiny_lerobot_leaf, monkeypatch, {})
    for error in (OSError("read error"), _SkipSampleError()):

        def inner(idx: int, error: Exception = error) -> dict[str, Any]:
            if idx < 20:
                raise error
            return {"idx": idx}

        monkeypatch.setattr(ds, "_getitem_inner", inner)
        ds._failures = [0, 0]
        caplog.clear()
        random.seed(0)
        assert all(ds[3]["idx"] >= 20 for _ in range(100))
        warnings = [r.getMessage() for r in caplog.records if "in a row" in r.getMessage()]
        assert warnings == [
            "Dataset local/libero: 20 reads failed in a row (decode error or no usable camera). "
            "This dataset is probably corrupt."
        ]
    monkeypatch.setattr(ds, "_getitem_inner", lambda idx: {"idx": idx})
    ds[0]
    assert ds._failures[0] == 0


def test_torchcodec_failure_is_a_decode_error(tmp_path: Path) -> None:
    import lerobot.datasets.video_utils as vu

    from reki.data.robotics.combined_dataset import DECODE_ERRORS
    from reki.data.robotics.lerobot_patches import install_lerobot_patches

    install_lerobot_patches()
    video = tmp_path / "corrupt.mp4"
    video.write_bytes(b"\x00" * 4096)
    with pytest.raises(DECODE_ERRORS):
        vu.decode_video_frames_torchcodec(video, [0.0], 1e-4)


def test_other_error_raises_with_dataset(
    tiny_lerobot_leaf: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _combined(tiny_lerobot_leaf, monkeypatch)

    def inner(idx: int) -> dict[str, Any]:
        raise KeyError("observation.state")

    monkeypatch.setattr(ds, "_getitem_inner", inner)
    with pytest.raises(RuntimeError, match=r"dataset=local/libero, local=13\).*KeyError") as info:
        ds[13]
    assert isinstance(info.value.__cause__, KeyError)


def _vl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import reki.data.text.llavaov_onefive as llava
    from reki.data.robotics.vl import VLSampleAdapter

    rows = [
        {
            "image": None if i == 1 else PILImage.new("RGB", (4, 4)),
            "conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}],
        }
        for i in range(3)
    ]
    features = Features(
        {"image": Image(), "conversations": [{"from": Value("string"), "value": Value("string")}]}
    )
    Dataset.from_list(rows, features=features).save_to_disk(str(tmp_path / "svit"))
    monkeypatch.setattr(llava, "llava_ext_path", lambda: str(tmp_path))
    return VLSampleAdapter([llava.LLava15OV("svit", 1)], preprocessor=None)


def test_vl_null_images_dropped_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vl = _vl(tmp_path, monkeypatch)
    assert len(vl) == 2 and all(r is not None for r in vl._datasets[0].ds["image"])
    calls: list[int] = []

    def flaky(idx: int) -> dict[str, Any]:
        calls.append(idx)
        if len(calls) == 1:
            raise OSError("truncated image")
        return {"idx": idx}

    monkeypatch.setattr(vl, "_getitem_inner", flaky)
    assert vl[0] == {"idx": calls[1]}

    def broken(idx: int) -> dict[str, Any]:
        raise KeyError("conversations")

    monkeypatch.setattr(vl, "_getitem_inner", broken)
    with pytest.raises(RuntimeError, match=r"dataset=svit, local=1\).*KeyError") as info:
        vl[1]
    assert isinstance(info.value.__cause__, KeyError)
