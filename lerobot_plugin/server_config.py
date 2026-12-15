"""Write the ``lerobot-policy-server`` YAML of an exported checkpoint.

    pixi run python -m lerobot_policy_reki.server_config <export_dir> --semantics=<label> \
        -o server.yaml

The names, shapes, fps and chunk size come from the exported ``config.json``. ``--semantics``
labels the units and conventions of your robot. Give the same label to
``lerobot-rollout --inference.semantics``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import draccus
import yaml
from lerobot.remote_inference.configs import ServerConfig


def server_config(
    export_dir: Path, semantics: str, endpoint: str = "tcp/127.0.0.1:7447"
) -> dict[str, Any]:
    """The server YAML of ``export_dir`` as a dict. Raises if ``config.json`` has no names."""
    cfg = json.loads((export_dir / "config.json").read_text())
    if not cfg.get("state_names") or not cfg.get("action_names"):
        raise ValueError(
            f"{export_dir / 'config.json'} has no state_names or action_names: export the "
            "checkpoint with --dataset <your_dataset>"
        )
    features = []
    for name, feature in cfg["input_features"].items():
        if feature["type"] == "VISUAL":
            c, h, w = feature["shape"]
            features.append({"name": name, "shape": [h, w, c], "dtype": "uint8", "kind": "rgb"})
        else:
            features.append(
                {
                    "name": name,
                    "shape": feature["shape"],
                    "dtype": "float32",
                    "names": cfg["state_names"],
                }
            )
    ((action_name, action),) = cfg["output_features"].items()
    action_feature = {
        "name": action_name,
        "shape": action["shape"],
        "dtype": "float32",
        "names": cfg["action_names"],
    }
    for feature in [*features, action_feature]:
        feature["semantics"] = semantics
    return {
        "deployment": "reki",
        # LeRobot defaults stay explicit, as in LeRobot's example server.yaml.
        "model": {"repo_or_path": str(export_dir.resolve()), "revision": None, "device": "cuda"},
        "execution": {
            "supported_modes": ["chunk"],
            "action_fps": float(cfg["fps"]),
            "n_action_steps": cfg["n_action_steps"],
        },
        "zenoh": {"mode": "peer", "listen_endpoints": [endpoint]},
        "semantics": semantics,
        "features": features,
        "action_feature": action_feature,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--semantics", required=True, help="label of your robot's conventions")
    parser.add_argument("--endpoint", default="tcp/127.0.0.1:7447")
    parser.add_argument("-o", "--output", type=Path, default=Path("server.yaml"))
    args = parser.parse_args()
    config = server_config(args.export_dir, args.semantics, args.endpoint)
    args.output.write_text(yaml.safe_dump(config, sort_keys=False))
    # Parse it as lerobot-policy-server does, so a bad file fails here and not at serve time.
    draccus.parse(config_class=ServerConfig, config_path=args.output, args=[])
    print(args.output)


if __name__ == "__main__":
    main()
