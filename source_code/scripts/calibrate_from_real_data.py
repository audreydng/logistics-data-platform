"""Calibrate generator parameters from two real Amazon datasets.

Sources:
  1. Kaggle Amazon Delivery Dataset (~13k deliveries)
     → traffic, weather, vehicle, area distributions
     → delivery_time, distance, agent_rating statistics
     Kaggle: https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset

  2. AWS Amazon Last Mile Routing Research Challenge (9,184 real US routes)
     → US metro area weights (5 cities: Boston, Austin, Chicago, Seattle, LA)
     → lat/lng bounding boxes per city
     → stops per route, packages per stop, service time distributions
     → peak hour patterns (departure time distribution)
     AWS Open Data (no account needed):
       aws s3 cp --no-sign-request s3://amazon-last-mile-challenges/ ./data/aws_lastmile --recursive

Usage:
  python scripts/calibrate_from_real_data.py \
      --kaggle  data/amazon_delivery.csv \
      --aws     data/aws_lastmile/almrrc2021_data_training \
      --output  config/calibration.yaml

If only one dataset is available, pass only that flag.
The other source falls back to sensible US-market defaults.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ── fallback defaults (US market, used when real data unavailable) ──────────
US_METRO_DEFAULTS = {
    "New York":    {"weight": 0.18, "lat": [40.50, 40.92], "lng": [-74.26, -73.70]},
    "Los Angeles": {"weight": 0.14, "lat": [33.70, 34.32], "lng": [-118.67, -118.15]},
    "Chicago":     {"weight": 0.12, "lat": [41.64, 42.02], "lng": [-87.94, -87.52]},
    "Seattle":     {"weight": 0.10, "lat": [47.49, 47.73], "lng": [-122.46, -122.24]},
    "Boston":      {"weight": 0.09, "lat": [42.23, 42.40], "lng": [-71.19, -70.99]},
    "Other":       {"weight": 0.37, "lat": [33.00, 47.00], "lng": [-122.00, -71.00]},
}

TRAFFIC_DEFAULTS    = {"Jam": 0.32, "High": 0.28, "Medium": 0.25, "Low": 0.15}
WEATHER_DEFAULTS    = {"Sunny": 0.45, "Cloudy": 0.25, "Rainy": 0.18, "Fog": 0.07, "Windy": 0.05}
AREA_DEFAULTS       = {"Metropolitan": 0.55, "Urban": 0.25, "Semi-Urban": 0.12, "Rural": 0.08}
VEHICLE_DEFAULTS    = {"van": 0.55, "motorcycle": 0.20, "bicycle": 0.15, "scooter": 0.10}
CATEGORY_DEFAULTS   = {"Electronics": 0.22, "Clothing": 0.18, "Grocery": 0.15,
                        "Books": 0.12, "Sports": 0.10, "Home": 0.23}

# US peak delivery windows (Amazon: morning sort + evening rush)
PEAK_WINDOWS_DEFAULT = ["07:00-09:00", "16:00-19:00"]


# ── helpers ──────────────────────────────────────────────────────────────────
def _norm(d: dict) -> dict:
    """Normalise dict values so they sum to 1.0."""
    total = sum(d.values())
    return {k: round(v / total, 4) for k, v in d.items()}


def _dist_from_series(s: pd.Series) -> dict:
    return _norm(s.value_counts(normalize=True).round(4).to_dict())


def _safe_stat(s: pd.Series, stat: str, default: float) -> float:
    try:
        val = getattr(s.dropna(), stat)()
        return round(float(val), 4) if not math.isnan(val) else default
    except Exception:
        return default


# ── Kaggle dataset analysis ──────────────────────────────────────────────────
def analyse_kaggle(csv_path: str) -> dict:
    print(f"  Loading Kaggle dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Rows: {len(df):,}  Columns: {list(df.columns)}")

    # normalise column names (dataset uses various casings)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    col = {c.lower(): c for c in df.columns}  # lowercase -> actual name

    def get(name):
        return col.get(name.lower())

    result = {}

    # traffic
    if get("traffic"):
        result["traffic_distribution"] = _dist_from_series(df[get("traffic")])
        print(f"    traffic: {result['traffic_distribution']}")
    else:
        result["traffic_distribution"] = TRAFFIC_DEFAULTS

    # weather
    if get("weather"):
        result["weather_distribution"] = _dist_from_series(df[get("weather")])
        print(f"    weather: {result['weather_distribution']}")
    else:
        result["weather_distribution"] = WEATHER_DEFAULTS

    # area
    if get("area"):
        result["area_distribution"] = _dist_from_series(df[get("area")])
        print(f"    area: {result['area_distribution']}")
    else:
        result["area_distribution"] = AREA_DEFAULTS

    # vehicle
    if get("vehicle"):
        result["vehicle_distribution"] = _dist_from_series(df[get("vehicle")])
        print(f"    vehicle: {result['vehicle_distribution']}")
    else:
        result["vehicle_distribution"] = VEHICLE_DEFAULTS

    # category
    if get("category"):
        result["category_distribution"] = _dist_from_series(df[get("category")])
    else:
        result["category_distribution"] = CATEGORY_DEFAULTS

    # delivery time
    dt_col = get("delivery_time") or get("time_taken(min)")
    result["delivery_time_mean"] = _safe_stat(df[dt_col], "mean", 45.0) if dt_col else 45.0
    result["delivery_time_std"]  = _safe_stat(df[dt_col], "std",  18.0) if dt_col else 18.0
    result["delivery_time_min"]  = _safe_stat(df[dt_col], "min",   8.0) if dt_col else 8.0
    result["delivery_time_max"]  = _safe_stat(df[dt_col], "max", 180.0) if dt_col else 180.0
    print(f"    delivery_time: mean={result['delivery_time_mean']} std={result['delivery_time_std']}")

    # distance
    dist_col = get("order_distance_km") or get("distance")
    result["distance_mean"] = _safe_stat(df[dist_col], "mean", 12.0) if dist_col else 12.0
    result["distance_std"]  = _safe_stat(df[dist_col], "std",   6.0) if dist_col else 6.0

    # agent
    rating_col = get("agent_rating")
    result["agent_rating_mean"] = _safe_stat(df[rating_col], "mean", 4.2) if rating_col else 4.2
    result["agent_rating_std"]  = _safe_stat(df[rating_col], "std",  0.5) if rating_col else 0.5
    age_col = get("agent_age")
    result["agent_age_mean"] = _safe_stat(df[age_col], "mean", 32.0) if age_col else 32.0

    return result


# ── AWS dataset analysis ─────────────────────────────────────────────────────
def analyse_aws(training_dir: str) -> dict:
    """Parse AWS Last Mile route JSON files to extract:
    - city/metro distribution and lat/lng bounding boxes
    - stops per route, packages per stop
    - departure time distribution (peak patterns)
    - service time distribution
    """
    base = Path(training_dir)
    # route data lives in route_data/  subdir, each file = one route
    route_dir = base / "route_data"
    if not route_dir.exists():
        # try flat structure
        route_dir = base
    route_files = list(route_dir.glob("*.json"))
    print(f"  Loading AWS dataset: {training_dir}")
    print(f"  Route files found: {len(route_files):,}")

    if not route_files:
        print("  WARNING: no route JSON files found, using US defaults")
        return _aws_defaults()

    cities = []
    lats, lngs = [], []
    stops_per_route = []
    departures = []       # hour of departure
    service_times = []

    for rf in route_files[:500]:   # sample 500 to stay fast
        try:
            data = json.loads(rf.read_text())

            # city / station_code prefix encodes city
            station = data.get("station_code", "")
            city = _station_to_city(station)
            cities.append(city)

            # stops
            stops = data.get("stops", {})
            stops_per_route.append(len(stops))

            # lat/lng from stops
            for s in stops.values():
                lat = s.get("lat") or (s.get("location", {}) or {}).get("lat")
                lng = s.get("lng") or (s.get("location", {}) or {}).get("lng")
                if lat and lng:
                    lats.append(lat); lngs.append(lng)

            # departure time
            dep = data.get("date_YYYY_MM_DD") or data.get("departure_time_utc", "")
            if dep and "T" in str(dep):
                try:
                    hour = int(str(dep).split("T")[1][:2])
                    departures.append(hour)
                except Exception:
                    pass

            # service time from packages
            packages = data.get("packages", {})
            for pkg in packages.values():
                st = pkg.get("planned_service_time_seconds")
                if st:
                    service_times.append(float(st) / 60.0)   # convert to minutes

        except Exception:
            continue

    # city distribution
    city_series = pd.Series(cities)
    city_dist = _dist_from_series(city_series)
    print(f"    city distribution: {city_dist}")

    # lat/lng bounding boxes per city
    city_bounds = _compute_city_bounds(route_files[:500])

    # stops per route
    spr = pd.Series(stops_per_route)
    stops_mean = round(float(spr.mean()), 1) if len(spr) else 25.0
    stops_std  = round(float(spr.std()),  1) if len(spr) else 8.0

    # peak hours
    peak_windows = _derive_peak_windows(departures) if departures else PEAK_WINDOWS_DEFAULT
    print(f"    peak windows: {peak_windows}")

    # service time
    sv = pd.Series(service_times)
    svc_mean = round(float(sv.mean()), 2) if len(sv) else 2.5
    svc_std  = round(float(sv.std()),  2) if len(sv) else 1.2

    return {
        "metro_distribution": city_dist if city_dist else _aws_defaults()["metro_distribution"],
        "metro_bounds":       city_bounds if city_bounds else _aws_defaults()["metro_bounds"],
        "stops_per_route_mean": stops_mean,
        "stops_per_route_std":  stops_std,
        "peak_windows":         peak_windows,
        "service_time_min_mean": svc_mean,
        "service_time_min_std":  svc_std,
    }


def _station_to_city(code: str) -> str:
    """Map station code prefix to city name. AWS uses 3-char prefixes."""
    mapping = {
        "DSE": "Seattle",   "DLA": "Los Angeles",
        "DCH": "Chicago",   "DBX": "Boston",
        "DAU": "Austin",
    }
    prefix = code[:3].upper() if code else ""
    return mapping.get(prefix, "Other")


def _compute_city_bounds(route_files) -> dict:
    bounds = {}
    for rf in route_files:
        try:
            data = json.loads(Path(rf).read_text())
            city = _station_to_city(data.get("station_code", ""))
            stops = data.get("stops", {})
            for s in stops.values():
                lat = s.get("lat") or (s.get("location", {}) or {}).get("lat")
                lng = s.get("lng") or (s.get("location", {}) or {}).get("lng")
                if lat and lng:
                    if city not in bounds:
                        bounds[city] = {"lat_min": lat, "lat_max": lat,
                                        "lng_min": lng, "lng_max": lng}
                    else:
                        bounds[city]["lat_min"] = min(bounds[city]["lat_min"], lat)
                        bounds[city]["lat_max"] = max(bounds[city]["lat_max"], lat)
                        bounds[city]["lng_min"] = min(bounds[city]["lng_min"], lng)
                        bounds[city]["lng_max"] = max(bounds[city]["lng_max"], lng)
        except Exception:
            continue
    # round
    return {c: {k: round(v, 4) for k, v in b.items()} for c, b in bounds.items()}


def _derive_peak_windows(departures: list[int]) -> list[str]:
    """Find the two most common departure-hour clusters."""
    if not departures:
        return PEAK_WINDOWS_DEFAULT
    counts = pd.Series(departures).value_counts().sort_index()
    # find peaks: hours above 75th percentile
    threshold = counts.quantile(0.75)
    peak_hours = sorted(counts[counts >= threshold].index.tolist())
    if not peak_hours:
        return PEAK_WINDOWS_DEFAULT
    # group contiguous hours
    windows = []
    start = peak_hours[0]
    prev  = peak_hours[0]
    for h in peak_hours[1:]:
        if h - prev > 1:
            windows.append(f"{start:02d}:00-{prev + 1:02d}:00")
            start = h
        prev = h
    windows.append(f"{start:02d}:00-{prev + 1:02d}:00")
    return windows[:2] if len(windows) >= 2 else PEAK_WINDOWS_DEFAULT


def _aws_defaults() -> dict:
    return {
        "metro_distribution": {c: v["weight"] for c, v in US_METRO_DEFAULTS.items()},
        "metro_bounds":       {c: {"lat_min": v["lat"][0], "lat_max": v["lat"][1],
                                   "lng_min": v["lng"][0], "lng_max": v["lng"][1]}
                               for c, v in US_METRO_DEFAULTS.items()},
        "stops_per_route_mean": 25.0,
        "stops_per_route_std":   8.0,
        "peak_windows":          PEAK_WINDOWS_DEFAULT,
        "service_time_min_mean": 2.5,
        "service_time_min_std":  1.2,
    }


# ── merge + write calibration.yaml ──────────────────────────────────────────
def build_calibration(kaggle: dict | None, aws: dict | None) -> dict:
    k = kaggle or {}
    a = aws    or _aws_defaults()

    return {
        "_sources": {
            "kaggle": "https://www.kaggle.com/datasets/sujalsuthar/amazon-delivery-dataset",
            "aws":    "https://registry.opendata.aws/amazon-last-mile-challenges/",
            "note":   "Distributions derived from real data; all generated records are synthetic.",
        },
        # ── from Kaggle ───────────────────────────────────────────────────
        "traffic_distribution":  k.get("traffic_distribution",  TRAFFIC_DEFAULTS),
        "weather_distribution":  k.get("weather_distribution",  WEATHER_DEFAULTS),
        "area_distribution":     k.get("area_distribution",     AREA_DEFAULTS),
        "vehicle_distribution":  k.get("vehicle_distribution",  VEHICLE_DEFAULTS),
        "category_distribution": k.get("category_distribution", CATEGORY_DEFAULTS),
        "delivery_time": {
            "mean": k.get("delivery_time_mean", 45.0),
            "std":  k.get("delivery_time_std",  18.0),
            "min":  k.get("delivery_time_min",   8.0),
            "max":  k.get("delivery_time_max", 180.0),
        },
        "distance": {
            "mean": k.get("distance_mean", 12.0),
            "std":  k.get("distance_std",   6.0),
        },
        "agent": {
            "rating_mean": k.get("agent_rating_mean", 4.2),
            "rating_std":  k.get("agent_rating_std",  0.5),
            "age_mean":    k.get("agent_age_mean",    32.0),
        },
        # ── from AWS ─────────────────────────────────────────────────────
        "metro_distribution":    a.get("metro_distribution"),
        "metro_bounds":          a.get("metro_bounds"),
        "stops_per_route": {
            "mean": a.get("stops_per_route_mean", 25.0),
            "std":  a.get("stops_per_route_std",   8.0),
        },
        "peak_windows":          a.get("peak_windows", PEAK_WINDOWS_DEFAULT),
        "service_time_minutes": {
            "mean": a.get("service_time_min_mean", 2.5),
            "std":  a.get("service_time_min_std",  1.2),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate generator from real Amazon data")
    ap.add_argument("--kaggle",  help="Path to amazon_delivery.csv")
    ap.add_argument("--aws",     help="Path to AWS training dir (almrrc2021_data_training)")
    ap.add_argument("--output",  default="config/calibration.yaml")
    args = ap.parse_args()

    kaggle_result = None
    aws_result    = None

    if args.kaggle:
        print("\n[1/2] Analysing Kaggle dataset...")
        kaggle_result = analyse_kaggle(args.kaggle)
    else:
        print("\n[1/2] No Kaggle path provided — using US market defaults")

    if args.aws:
        print("\n[2/2] Analysing AWS dataset...")
        aws_result = analyse_aws(args.aws)
    else:
        print("\n[2/2] No AWS path provided — using US market defaults")

    print("\n[3/3] Writing calibration.yaml...")
    cal = build_calibration(kaggle_result, aws_result)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        yaml.dump(cal, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    print(f"  Saved to: {out}")
    print("\nDone. Now run: python scripts/run_generator.py --config config/generator_config.yaml")


if __name__ == "__main__":
    main()
