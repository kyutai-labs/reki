"""``lerobot_policy_reki.server_config`` writes a server YAML that LeRobot parses, from the names,
shapes, fps and chunk size of an exported ``config.json``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

STATE_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
ACTION_NAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]


def _export(tmp_path: Path, names: bool = True) -> Path:
    config = {
        "type": "reki",
        "input_features": {
            "observation.images.front": {"type": "VISUAL", "shape": [3, 240, 320]},
            "observation.state": {"type": "STATE", "shape": [7]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        "state_names": STATE_NAMES if names else None,
        "action_names": ACTION_NAMES if names else None,
        "fps": 15,
        "n_action_steps": 15,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def test_cli_writes_a_server_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import draccus
    from lerobot.remote_inference.configs import ServerConfig

    from lerobot_policy_reki import server_config

    out = tmp_path / "server.yaml"
    argv = ["x", str(_export(tmp_path)), "--semantics=my-robot-v1", "-o", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    server_config.main()

    cfg = draccus.parse(config_class=ServerConfig, config_path=out, args=[])
    assert cfg.model.repo_or_path == str(tmp_path.resolve())
    assert cfg.execution.n_action_steps == 15
    assert cfg.execution.supported_modes == ["chunk"]
    assert cfg.execution.action_fps == 15.0
    image, state = cfg.features
    assert (image.name, image.shape, image.kind, image.dtype) == (
        "observation.images.front",
        (240, 320, 3),
        "rgb",
        "uint8",
    )
    assert state.names == tuple(STATE_NAMES)
    assert cfg.action_feature is not None
    assert cfg.action_feature.names == tuple(ACTION_NAMES)
    assert {f.semantics for f in [*cfg.features, cfg.action_feature]} == {"my-robot-v1"}


def test_missing_names_fail(tmp_path: Path) -> None:
    from lerobot_policy_reki.server_config import server_config

    with pytest.raises(ValueError, match="--dataset"):
        server_config(_export(tmp_path, names=False), "my-robot-v1")
