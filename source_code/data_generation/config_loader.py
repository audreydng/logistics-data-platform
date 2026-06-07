"""Đọc và validate config YAML."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class GeneratorConfig:
    raw: dict

    @property
    def seed(self):
        return int(self.raw["random_seed"])

    def section(self, key):
        return self.raw[key]

    def get(self, *keys, default=None):
        node = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node


# Note: distribution params (traffic/weather/area/geography) come from
# config/calibration.yaml now, not generator_config.yaml. 'skew' removed.
REQUIRED = ["random_seed", "n_agents", "n_stores", "days_history",
            "orders_per_day", "schema_evolution",
            "duplicate_rate_offline", "streaming", "output"]


def load_config(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise ValueError(f"Config thiếu key: {missing}")
    return GeneratorConfig(raw=raw)
