"""Optional DuoRT inference backend tests for ``RekiPolicy``."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import safetensors.torch as st
import torch

pytestmark = pytest.mark.cpu


def _spec(**overrides: Any) -> Any:
    from reki.inference.spec import InferenceSpec

    kw: dict[str, Any] = {
        "benchmark": "libero",
        "dataset": "libero",
        "embodiment": "single_arm_ee_euler",
        "robot_type": "franka",
        "control_mode": "delta end-effector",
        "prompt_fps": 10,
        "chunk_size": 10,
        "n_action_steps": 10,
        "camera_keys": ["camera_top", "camera_wrist_left"],
        "camera_indices": [0, 1],
        "state_dim": 8,
        "state_slice": [0, 1, 2, 3, 4, 5, None, 6],
        "state_euler_blocks": [[3, 6]],
        "state_recenter_roll": True,
        "action_dim": 7,
        "euler_rot_dims": [3, 6],
        "state_layout": "test",
        "per_task_stats": False,
        "stats_keys": ["shared"],
        "tasks": [],
    }
    kw.update(overrides)
    return InferenceSpec(**kw)


def _stats() -> dict[str, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
    state_st = {"qk01": torch.full((8,), -1.0), "qk99": torch.full((8,), 1.0)}
    action_st = {"qk01": torch.full((7,), -1.0), "qk99": torch.full((7,), 1.0)}
    return {"shared": (state_st, action_st)}


class _StubFastShard:
    def __init__(self) -> None:
        self.reset_calls: list[int] = []

    def reset_episode(self, stream_id: int) -> None:
        self.reset_calls.append(stream_id)


class _StubRekiProcessor:
    def __init__(self, camera_resolutions: tuple[tuple[int, int], ...]) -> None:
        self.camera_resolutions = camera_resolutions
        self.camera_keys: tuple[str, ...] = ()

    @classmethod
    def from_checkpoint(
        cls,
        config: dict[str, Any],
        ckpt_dir: Path,
        *,
        embodiment_tag: str | None = None,
        camera_resolutions: tuple[tuple[int, int], ...] | None = None,
    ) -> _StubRekiProcessor:
        del config, ckpt_dir, embodiment_tag
        assert camera_resolutions is not None
        return cls(camera_resolutions)

    def model_init_kwargs(self) -> dict[str, Any]:
        return {
            "embodiment_tag": "single_arm_ee_euler",
            "camera_resolutions": self.camera_resolutions,
        }

    def preprocess_observation(
        self,
        obs: dict[str, Any],
        *,
        slow_obs_shape: tuple[int, ...],
        fast_obs_shape: tuple[int, ...],
        fast_obs_is_noise: bool,
    ) -> Any:
        # Mirror RekiProcessor: require either raw state or pre-normalized fast_obs under adaln.
        if (
            "state" not in obs
            and "fast_obs" not in obs
            and fast_obs_shape
            and not fast_obs_is_noise
        ):
            raise ValueError("Reki state_encoding='adaln' requires 'state' or 'fast_obs'")
        slow_t = torch.zeros(slow_obs_shape, dtype=torch.float32) if slow_obs_shape else None
        fast_t = (
            torch.as_tensor(obs["fast_obs"], dtype=torch.float32)[: fast_obs_shape[0]]
            if ("fast_obs" in obs and fast_obs_shape)
            else None
        )
        return SimpleNamespace(slow_obs=slow_t, fast_obs=fast_t)


class _StubEngine:
    def __init__(self, ckpt_path: str, **kwargs: Any) -> None:
        self.ckpt_path = ckpt_path
        self.kwargs = kwargs
        cam_res = kwargs["model_kwargs"]["camera_resolutions"]
        max_h = max(h for h, _ in cam_res)
        max_w = max(w for _, w in cam_res)
        self.slow_obs_shape = (len(cam_res), 3, max_h, max_w)
        self.fast_obs_shape = (8,)
        self.shard = _StubFastShard()
        self.deployment = SimpleNamespace(fast_shards=[self.shard])
        self.prompts: list[str] = []
        self.infer_calls: list[tuple[bool, bool, torch.Tensor | None]] = []
        self.engine_resets = 0
        self.started = False
        self.stopped = False

    def set_prompt(self, prompt: str) -> None:
        self.prompts.append(prompt)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def reset(self) -> None:
        self.engine_resets += 1

    def should_refresh_slow(self, stream_id: int) -> bool:
        del stream_id
        return False

    def infer_chunk(
        self,
        slow_obs: torch.Tensor | None,
        fast_obs: torch.Tensor | None,
        *,
        wait_slow: bool,
        cpu: bool,
    ) -> torch.Tensor:
        del cpu
        self.infer_calls.append((slow_obs is not None, wait_slow, fast_obs))
        out = torch.zeros((1, 10, 7), dtype=torch.float32)
        out[..., 0] = 0.25
        out[..., 6] = -0.5
        return out


def test_parse_cuda_device_id() -> None:
    from reki.inference.duort_backend import parse_cuda_device_id

    assert parse_cuda_device_id("cuda") == 0
    assert parse_cuda_device_id("cuda:3") == 3
    with pytest.raises(ValueError, match="CUDA device"):
        parse_cuda_device_id("cpu")


def test_from_pretrained_rejects_duort_flags_on_pytorch_backend() -> None:
    from reki import RekiPolicy

    with pytest.raises(ValueError, match="backend='duort'"):
        RekiPolicy.from_pretrained("dummy", backend="pytorch", async_slow=True)
    with pytest.raises(ValueError, match="backend='duort'"):
        RekiPolicy.from_pretrained("dummy", backend="pytorch", fast_precision="fp8")


@pytest.mark.parametrize("use_ema", [True, False])
def test_duort_backend_ema_parent_yaml_3cam_and_reset(
    use_ema: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import reki.inference.duort_backend as duort_mod
    import reki.inference.policy as policy_mod
    from reki import RekiPolicy
    from reki.inference.duort_backend import DuoRTRekiRunner

    run_dir = tmp_path / "run_01"
    ckpt = run_dir / "checkpoint-100"
    ckpt.mkdir(parents=True)
    # Run-level train_config.yaml + raw checkpoint config.json + model.safetensors + ema.safetensors
    (run_dir / "train_config.yaml").write_text("image_size: 448\n", encoding="utf-8")
    (ckpt / "config.json").write_text(json.dumps({"model_type": "reki"}), encoding="utf-8")
    st.save_file(
        {"w": torch.zeros((2, 2)), "frozen": torch.full((2,), 3.0)},
        str(ckpt / "model.safetensors"),
    )
    st.save_file({"w": torch.ones((2, 2))}, str(ckpt / "ema.safetensors"))

    leaf = tmp_path / "leaf_3cam"
    (leaf / "meta").mkdir(parents=True)
    (leaf / "meta" / "info.json").write_text(
        json.dumps(
            {
                "features": {
                    "images.rgb.head": {"shape": [480, 640, 3]},
                    "observation.images.left": {"shape": [240, 320, 3]},
                    "observation.images.side": {"shape": [256, 256, 3]},
                }
            }
        ),
        encoding="utf-8",
    )

    spec = _spec(
        dataset="unit_custom_cams",
        camera_keys=["camera_top", "camera_wrist_left", "camera_side_1"],
        camera_indices=[0, 1, 3],
        camera_names=["head", "left", "side"],
    )
    stats = _stats()
    train_cfg = SimpleNamespace(state_encoding="adaln", image_size=448, prompt_verbosity=1)
    custom_ds = replace(
        duort_mod.DATASETS["libero"],
        cameras={"images.rgb.head": "observation.images.camera_top"},
    )
    monkeypatch.setitem(duort_mod.DATASETS, "unit_custom_cams", custom_ds)
    monkeypatch.setattr(policy_mod.TrainConfig, "from_checkpoint", lambda d: train_cfg)
    monkeypatch.setattr(policy_mod, "inference_spec_for", lambda d, c, ds: (spec, stats))
    monkeypatch.setattr(duort_mod, "trained_leaves", lambda ds, c: [leaf])

    resolved_paths: list[Path] = []

    def _resolve_ckpt(p: Path) -> tuple[dict[str, str], Path]:
        resolved_paths.append(Path(p))
        return {"type": "reki"}, Path(p)

    monkeypatch.setitem(sys.modules, "duort", SimpleNamespace(Engine=_StubEngine))
    monkeypatch.setitem(sys.modules, "duort.models", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "duort.models.hub",
        SimpleNamespace(resolve_checkpoint=_resolve_ckpt),
    )
    monkeypatch.setitem(
        sys.modules,
        "duort.models.reki",
        SimpleNamespace(RekiProcessor=_StubRekiProcessor),
    )

    policy = RekiPolicy.from_pretrained(
        ckpt,
        device="cuda:0",
        use_ema=use_ema,
        backend="duort",
        fast_precision="fp8",
        async_slow=True,
    )
    runner = policy.policy
    assert isinstance(runner, DuoRTRekiRunner)
    view_dir = resolved_paths[0]
    assert (view_dir / "train_config.yaml").is_file()
    assert not (view_dir / "ema.safetensors").exists()
    loaded_sd = st.load_file(str(view_dir / "model.safetensors"))
    want_w = torch.ones((2, 2)) if use_ema else torch.zeros((2, 2))
    assert torch.equal(loaded_sd["w"], want_w)
    assert torch.equal(loaded_sd["frozen"], torch.full((2,), 3.0))

    engine: _StubEngine = runner.engine
    assert engine.started
    # 480x640 -> 384x512, 240x320 -> 256x320, 256x256 -> 256x256 under max_pixels=448^2
    assert engine.kwargs["model_kwargs"]["camera_resolutions"] == (
        (384, 512),
        (256, 320),
        (256, 256),
    )
    assert engine.kwargs["model_kwargs"]["camera_indices"] == (0, 1, 3)
    assert engine.kwargs["model_kwargs"]["prompt_verbosity"] == 1
    assert engine.shard.reset_calls == [0]

    images = {k: np.zeros((32, 32, 3), dtype=np.uint8) for k in spec.camera_keys}
    state = np.zeros((spec.state_dim,), dtype=np.float32)

    act1 = policy.predict(images, state, "pick bowl")
    assert act1.shape == (10, 7) and act1.dtype == np.float32
    np.testing.assert_allclose(act1[:, 0], 0.25, atol=1e-6)
    np.testing.assert_allclose(act1[:, 6], 0.5, atol=1e-6)
    assert engine.infer_calls[-1][:2] == (True, True)

    act2 = policy.predict(images, state, "pick bowl")
    assert act2.shape == (10, 7)
    assert engine.infer_calls[-1][:2] == (False, False)

    policy.reset()
    assert engine.engine_resets == 1
    assert engine.shard.reset_calls == [0, 0]
    policy.predict(images, state, "pick bowl")
    assert engine.infer_calls[-1][:2] == (True, True)

    runner.close()
    assert engine.stopped
    assert not view_dir.exists()
