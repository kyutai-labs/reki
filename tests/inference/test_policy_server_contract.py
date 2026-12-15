"""``lerobot-policy-server`` serves the plugin through LeRobot's ``PolicyRunner``: the runner must
admit it as one chunk per stride, and a session reset must clear the register memory. A stub stands
in for the model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

N_STEPS = 30  # history_stride_s = 1 s at 30 fps
STATE_DIM = 6
IMAGE_HWC = (24, 32, 3)
CAMERA = "observation.images.front"


class _StubInner:
    """``reki.RekiPolicy`` without the model: the register memory is the list of seen frames."""

    def __init__(self) -> None:
        self.policy = torch.nn.Linear(1, 1)
        self.memory: list[np.ndarray] = []

    def reset(self) -> None:
        self.memory.clear()

    def predict(
        self,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        task: str,
        stats_key: str | None = None,
    ) -> np.ndarray:
        self.memory.append(state.copy())
        return np.zeros((N_STEPS, STATE_DIM), dtype=np.float32)


def _policy() -> Any:
    from lerobot.configs.types import FeatureType, PolicyFeature

    from lerobot_policy_reki import RekiConfig, RekiPolicy

    h, w, c = IMAGE_HWC
    cfg = RekiConfig(
        input_features={
            CAMERA: PolicyFeature(type=FeatureType.VISUAL, shape=(c, h, w)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(STATE_DIM,))},
        camera_map={CAMERA: "camera_top"},
        fps=30.0,
        n_action_steps=N_STEPS,
        device="cpu",
    )
    policy = RekiPolicy(cfg, _StubInner())  # type: ignore[arg-type]
    return policy.eval()


def _runner(policy: Any, **kwargs: Any) -> Any:
    from lerobot.inference import FeatureSpec, PolicyRunner

    from lerobot_policy_reki.processor_reki import make_reki_pre_post_processors

    names = tuple(f"joint_{i}.pos" for i in range(STATE_DIM))
    return PolicyRunner(
        policy,
        *make_reki_pre_post_processors(policy.config),
        action_interval=1 / 30,
        features=(
            FeatureSpec("observation.state", (STATE_DIM,), "float32", names=names, semantics="v1"),
            FeatureSpec(CAMERA, IMAGE_HWC, "uint8", kind="rgb", semantics="rgb-v1"),
        ),
        action_feature=FeatureSpec("action", (STATE_DIM,), "float32", names=names, semantics="v1"),
        **kwargs,
    )


def _snapshot(t: float = 0.0) -> Any:
    from lerobot.inference import ObservationSnapshot

    return ObservationSnapshot(
        {
            "observation.state": np.full(STATE_DIM, t, dtype=np.float32),
            CAMERA: np.zeros(IMAGE_HWC, dtype=np.uint8),
        },
        t,
        "put the bowl on the plate",
        observation_id=f"obs{t}",
    )


@pytest.mark.cpu
def test_runner_serves_one_chunk_per_stride_and_resets_the_memory() -> None:
    policy = _policy()
    runner = _runner(policy)
    caps = runner.capabilities
    assert (caps.prediction_steps, caps.execution_steps) == (N_STEPS, N_STEPS)
    assert [m.value for m in caps.modes] == ["chunk"]
    for t in range(3):
        chunk = runner.predict(_snapshot(float(t)))
        assert tuple(chunk.canonical_actions.shape) == (N_STEPS, STATE_DIM)
    assert len(policy.reki.memory) == 3
    runner.reset(full=True)
    assert policy.reki.memory == []
