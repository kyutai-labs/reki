"""Optional DuoRT CUDA-Graph inference runner for ``RekiPolicy``."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from reki.data.robotics.registry import DATASETS
from reki.inference.features import decode_action, model_state, prep_eval_state
from reki.inference.spec import InferenceSpec, Stats, select_stats, trained_leaves
from reki.policy.train_config import TrainConfig
from reki.vlm.qwen3_5.image_processor import smart_resize

_MIN_PIXELS = 65536
_RESIZE_FACTOR = 32


def parse_cuda_device_id(device: str) -> int:
    """Parse a CUDA device string (``'cuda'`` or ``'cuda:<index>'``) into an integer GPU id."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(
            f"DuoRT backend requires a CUDA device ('cuda' or 'cuda:<id>'), got {device!r}"
        )
    return 0 if dev.index is None else int(dev.index)


def _prepare_checkpoint_view(ckpt_dir: Path, *, use_ema: bool) -> Path | None:
    """Create a temporary checkpoint view when EMA overlay/omission or parent YAML is needed."""
    has_ema = (ckpt_dir / "ema.safetensors").is_file()
    needs_parent_yaml = (
        not (ckpt_dir / "train_config.yaml").is_file()
        and (ckpt_dir.parent / "train_config.yaml").is_file()
    )
    if not has_ema and not needs_parent_yaml:
        return None

    tmp_dir = Path(tempfile.mkdtemp(prefix="reki_duort_ckpt_"))
    try:
        overlay_ema = use_ema and has_ema
        for entry in ckpt_dir.iterdir():
            if entry.name == "ema.safetensors":
                continue
            if overlay_ema and entry.name == "model.safetensors":
                continue
            os.symlink(entry.resolve(), tmp_dir / entry.name)

        if needs_parent_yaml:
            os.symlink(
                (ckpt_dir.parent / "train_config.yaml").resolve(),
                tmp_dir / "train_config.yaml",
            )

        if overlay_ema:
            state_dict = load_file(str(ckpt_dir / "model.safetensors"))
            ema_state = load_file(str(ckpt_dir / "ema.safetensors"))
            for key, tensor in ema_state.items():
                if key in state_dict:
                    state_dict[key] = tensor
            save_file(state_dict, str(tmp_dir / "model.safetensors"))
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return tmp_dir


def _shape_to_hw(shape: Sequence[Any]) -> tuple[int, int] | None:
    if len(shape) != 3:
        return None
    s0, s1, s2 = int(shape[0]), int(shape[1]), int(shape[2])
    if s0 == 3 and s2 != 3:
        return s1, s2
    if s2 == 3:
        return s0, s1
    return None


def _resolve_camera_resolutions(
    ckpt_dir: Path,
    train_cfg: TrainConfig,
    spec: InferenceSpec,
) -> tuple[tuple[int, int], ...]:
    """Resolve factor-32 ``smart_resize`` target ``(H, W)`` per camera in ``spec.camera_keys``."""
    img_sz = int(train_cfg.image_size)
    max_pixels = img_sz * img_sz

    cfg_path = ckpt_dir / "config.json"
    if cfg_path.is_file():
        cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cam_map = cfg_raw.get("camera_map") if isinstance(cfg_raw, Mapping) else None
        in_feats = cfg_raw.get("input_features") if isinstance(cfg_raw, Mapping) else None
        if isinstance(cam_map, Mapping) and isinstance(in_feats, Mapping):
            inv_map = {str(v): str(k) for k, v in cam_map.items()}
            from_cfg: list[tuple[int, int]] = []
            for ck in spec.camera_keys:
                fk = inv_map.get(ck)
                feat = in_feats.get(fk) if fk is not None else None
                raw_sh = feat.get("shape") if isinstance(feat, Mapping) else None
                hw = _shape_to_hw(raw_sh) if isinstance(raw_sh, Sequence) else None
                if hw is not None:
                    from_cfg.append(
                        smart_resize(hw[0], hw[1], _RESIZE_FACTOR, _MIN_PIXELS, max_pixels)
                    )
            if len(from_cfg) == len(spec.camera_keys) and from_cfg:
                return tuple(from_cfg)

    cam_names = spec.camera_names
    leaves = trained_leaves(spec.dataset, train_cfg)
    info_path = leaves[0] / "meta" / "info.json" if leaves else None
    if info_path is not None and info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        feats = info.get("features") if isinstance(info, Mapping) else None
        if isinstance(feats, Mapping):
            ds_spec = DATASETS.get(spec.dataset)
            by_role_short: dict[str, str] = {}
            by_feat_short: dict[str, str] = {}
            if ds_spec is not None:
                for feat_key, role_key in ds_spec.cameras.items():
                    if feat_key in feats:
                        by_role_short.setdefault(role_key.rsplit(".", 1)[-1], feat_key)
                        by_feat_short.setdefault(feat_key.rsplit(".", 1)[-1], feat_key)

            from_meta: list[tuple[int, int]] = []
            for idx, ck in enumerate(spec.camera_keys):
                fk = by_role_short.get(ck)
                if fk is None and cam_names is not None and idx < len(cam_names):
                    cname = cam_names[idx]
                    fk = by_feat_short.get(cname) or f"observation.images.{cname}"
                feat = feats.get(fk) if fk is not None else None
                raw_sh = feat.get("shape") if isinstance(feat, Mapping) else None
                hw = _shape_to_hw(raw_sh) if isinstance(raw_sh, Sequence) else None
                if hw is not None:
                    from_meta.append(
                        smart_resize(hw[0], hw[1], _RESIZE_FACTOR, _MIN_PIXELS, max_pixels)
                    )
            if len(from_meta) == len(spec.camera_keys) and from_meta:
                return tuple(from_meta)

    raise ValueError(
        f"Could not resolve camera input resolutions for {spec.camera_keys} from {ckpt_dir} "
        f"or dataset {spec.dataset!r} metadata"
    )


class DuoRTRekiRunner(torch.nn.Module):
    """Run a REKI checkpoint through DuoRT Slow/Fast CUDA Graphs with stateful register cache."""

    def __init__(
        self,
        ckpt_dir: Path,
        train_cfg: TrainConfig,
        spec: InferenceSpec,
        stats: Stats,
        *,
        device: str = "cuda",
        use_ema: bool = True,
        fast_precision: Literal["bf16", "fp8"] = "bf16",
        async_slow: bool = False,
        slow_rate_hz: float = 10.0,
        fast_rate_hz: float = 30.0,
        max_slow_age_s: float = 1.0,
    ) -> None:
        super().__init__()
        if fast_precision not in ("bf16", "fp8"):
            raise ValueError(f"fast_precision must be 'bf16' or 'fp8', got {fast_precision!r}")
        if slow_rate_hz <= 0.0 or fast_rate_hz <= 0.0:
            raise ValueError("slow_rate_hz and fast_rate_hz must be positive")
        if max_slow_age_s <= 0.0:
            raise ValueError("max_slow_age_s must be positive")

        gpu_id = parse_cuda_device_id(device)
        try:
            import duort  # type: ignore[import-not-found]
            from duort.models.hub import resolve_checkpoint  # type: ignore[import-not-found]
            from duort.models.reki import RekiProcessor  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "The 'duort' backend requires DuoRT (`pip install --no-build-isolation "
                '"git+https://github.com/duort-project/duort.git"`).'
            ) from exc

        self.spec = spec
        self.stats = stats
        self.train_cfg = train_cfg
        self.device_str = device
        self.fast_precision = fast_precision
        self.async_slow = bool(async_slow)
        self.max_slow_age_s = float(max_slow_age_s)

        self._tmp_view_dir = _prepare_checkpoint_view(ckpt_dir, use_ema=use_ema)
        source_dir = self._tmp_view_dir if self._tmp_view_dir is not None else ckpt_dir

        try:
            cfg_dict, resolved_dir = resolve_checkpoint(source_dir)
            cam_res = _resolve_camera_resolutions(ckpt_dir, train_cfg, spec)

            self._processor: Any = RekiProcessor.from_checkpoint(
                cfg_dict,
                resolved_dir,
                embodiment_tag=spec.embodiment,
                camera_resolutions=cam_res,
            )
            self._processor.camera_keys = tuple(spec.camera_keys)

            model_kwargs: dict[str, Any] = dict(self._processor.model_init_kwargs())
            model_kwargs["embodiment_tag"] = spec.embodiment
            model_kwargs["camera_resolutions"] = cam_res
            model_kwargs["chunk_size"] = spec.chunk_size
            model_kwargs["action_dim"] = spec.action_dim
            if spec.camera_indices is not None:
                model_kwargs["camera_indices"] = tuple(spec.camera_indices)
            model_kwargs["robot_type"] = spec.robot_type
            model_kwargs["control_mode"] = spec.control_mode or ""
            model_kwargs["prompt_verbosity"] = int(train_cfg.prompt_verbosity)
            if spec.prompt_fps is not None:
                model_kwargs["prompt_fps"] = float(spec.prompt_fps)

            self._lock = threading.Lock()
            self._last_task: str | None = None
            self._last_slow_t: float = 0.0
            self._needs_slow_sync = True
            self._closed = False

            self.engine: Any = duort.Engine(
                str(resolved_dir),
                slow_devices=[gpu_id],
                fast_devices=[gpu_id],
                slow_rate_hz=float(slow_rate_hz),
                fast_rate_hz=float(fast_rate_hz),
                fast_precision=fast_precision,
                rtc_inpaint=False,
                interpolate_actions=False,
                prompt="warmup",
                auto_start=False,
                model_kwargs=model_kwargs,
            )
            try:
                self.engine.set_prompt("warmup")
                self.engine.start()
                self._clear_registers_locked()
            except Exception:
                self.engine.stop()
                raise
        except Exception:
            if self._tmp_view_dir is not None:
                shutil.rmtree(self._tmp_view_dir, ignore_errors=True)
                self._tmp_view_dir = None
            raise

        atexit.register(self.close)

    def _clear_registers_locked(self) -> None:
        for shard in self.engine.deployment.fast_shards:
            shard.reset_episode(0)

    def reset_episode(self) -> None:
        """Drain any in-flight async Slow pass and clear the action expert's register ring."""
        with self._lock:
            self.engine.reset()
            self._clear_registers_locked()
            self._needs_slow_sync = True
            self._last_task = None
            self._last_slow_t = 0.0

    def close(self) -> None:
        """Stop the DuoRT runtime and remove any temporary checkpoint view."""
        if not self._closed:
            self._closed = True
            self.engine.stop()
            if self._tmp_view_dir is not None:
                shutil.rmtree(self._tmp_view_dir, ignore_errors=True)
                self._tmp_view_dir = None

    @torch.inference_mode()
    def predict(
        self,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        task: str,
        stats_key: str | None = None,
    ) -> np.ndarray:
        """Predict the next ``n_action_steps`` unnormalized actions in dataset native units."""
        state_stats, action_stats = select_stats(self.stats, self.spec.per_task_stats, stats_key)
        raw_model_st = torch.from_numpy(model_state(self.spec, state))
        norm_st: torch.Tensor | None = None
        if self.train_cfg.state_encoding == "adaln":
            norm_st = prep_eval_state(raw_model_st, state_stats, dataset=self.spec.dataset)

        ordered_frames = [images[k] for k in self.spec.camera_keys]
        with self._lock:
            now = time.monotonic()
            stale_slow = (now - self._last_slow_t) >= self.max_slow_age_s
            wait_slow = (
                (not self.async_slow)
                or self._needs_slow_sync
                or stale_slow
                or (task != self._last_task)
            )
            push_slow = wait_slow or bool(self.engine.should_refresh_slow(0))
            obs_payload: dict[str, Any] = {
                "images": ordered_frames,
                "task": task,
            }
            if norm_st is not None:
                obs_payload["fast_obs"] = norm_st
            proc = self._processor.preprocess_observation(
                obs_payload,
                slow_obs_shape=self.engine.slow_obs_shape if push_slow else (),
                fast_obs_shape=self.engine.fast_obs_shape,
                fast_obs_is_noise=False,
            )
            if push_slow:
                self.engine.set_prompt(task)
                self._last_task = task
                self._last_slow_t = now
            chunk_t = self.engine.infer_chunk(
                proc.slow_obs if push_slow else None,
                proc.fast_obs,
                wait_slow=wait_slow,
                cpu=True,
            )
            self._needs_slow_sync = False

        if chunk_t.ndim == 3:
            chunk_t = chunk_t[0]
        sliced = chunk_t[: self.spec.n_action_steps, : self.spec.action_dim].to(torch.float32).cpu()
        rot = self.spec.euler_rot_dims
        return decode_action(
            sliced,
            action_stats,
            dataset=self.spec.dataset,
            euler_rot_dims=(rot[0], rot[1]) if rot is not None else None,
        ).astype(np.float32)
