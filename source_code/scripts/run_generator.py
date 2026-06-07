"""Entrypoint Section 01 — sinh offline + streaming + quality report."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_generation.config_loader import load_config
from data_generation.datagen import (generate_offline, write_offline, maybe_sink_postgres,
                               generate_stream, write_stream)
from data_generation.quality_report import build_report, write_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg.seed)
    out = cfg.section("output")

    print("[1/4] offline...")
    tables = generate_offline(cfg, rng)
    write_offline(tables, out["offline_dir"])
    maybe_sink_postgres(tables, cfg)
    print(f"      orders={len(tables['orders'])} deliveries={len(tables['deliveries'])}")

    print("[2/4] streaming...")
    stream = generate_stream(cfg, rng, tables["orders"]["order_id"].values,
                             tables["agents"]["agent_id"].values)
    write_stream(stream, out["streaming_dir"])
    print(f"      events={len(stream)}")

    print("[3/4] quality report...")
    write_report(build_report(tables, stream), out["reports_dir"])
    print("[4/4] done. xem output/reports/quality_report.md")


if __name__ == "__main__":
    main()
