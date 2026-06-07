"""Quality report kiểm chứng các challenge trong dữ liệu sinh ra."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd


def build_report(tables, stream):
    orders, deliveries = tables["orders"], tables["deliveries"]
    cutoff = pd.Timestamp("2025-04-01")
    old = orders[pd.to_datetime(orders["order_ts"]) < cutoff]
    new = orders[pd.to_datetime(orders["order_ts"]) >= cutoff]
    late = (pd.to_datetime(stream["created_ts"]) > pd.to_datetime(stream["event_timestamp"])).mean()
    return {
        "skew_area_pct": (orders["area"].value_counts(normalize=True) * 100).round(2).to_dict(),
        "skew_traffic_pct": (orders["traffic"].value_counts(normalize=True) * 100).round(2).to_dict(),
        "cardinality": {
            "orders_rows": int(len(orders)),
            "distinct_order_id": int(orders["order_id"].nunique()),
            "distinct_agent_id": int(orders["agent_id"].nunique()),
            "distinct_store_id": int(orders["store_id"].nunique()),
        },
        "schema_evolution": {
            "weather_null_pct_old": round(old["weather"].isna().mean() * 100, 2),
            "weather_null_pct_new": round(new["weather"].isna().mean() * 100, 2),
        },
        "duplicate_offline": {
            "deliveries_rows": int(len(deliveries)),
            "distinct_delivery_id": int(deliveries["delivery_id"].nunique()),
            "duplicate_order_id_rows": int(deliveries.duplicated(subset=["order_id"]).sum()),
        },
        "streaming": {
            "total_events": int(len(stream)),
            "late_arrival_pct": round(late * 100, 2),
            "duplicate_event_rows": int(stream.duplicated(subset=["event_id"]).sum()),
            "burst_event_pct": round(stream["burst_flag"].mean() * 100, 2),
        },
    }


def write_report(rep, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "quality_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = ["# Data Quality Report\n", "## Skew — area (%)"]
    md += [f"- {k}: {v}%" for k, v in rep["skew_area_pct"].items()]
    md += ["\n## Skew — traffic (%)"] + [f"- {k}: {v}%" for k, v in rep["skew_traffic_pct"].items()]
    md += ["\n## Cardinality"] + [f"- {k}: {v}" for k, v in rep["cardinality"].items()]
    md += ["\n## Schema Evolution (null weather)",
           f"- partition cũ: {rep['schema_evolution']['weather_null_pct_old']}%",
           f"- partition mới: {rep['schema_evolution']['weather_null_pct_new']}%"]
    md += ["\n## Duplicate (offline)"] + [f"- {k}: {v}" for k, v in rep["duplicate_offline"].items()]
    md += ["\n## Streaming"] + [f"- {k}: {v}" for k, v in rep["streaming"].items()]
    (out / "quality_report.md").write_text("\n".join(md), encoding="utf-8")
