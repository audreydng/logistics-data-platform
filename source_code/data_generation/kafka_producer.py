"""Đẩy streaming events vào Kafka topic 'delivery_events' (cho Flink tiêu thụ).

Dùng confluent-kafka. Chạy sau khi generator đã tạo events.jsonl.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path


def produce(jsonl_path: str, bootstrap: str = "localhost:9092",
            topic: str = "delivery_events", rate_per_sec: int = 500):
    from confluent_kafka import Producer
    p = Producer({"bootstrap.servers": bootstrap})
    n = 0
    with Path(jsonl_path).open(encoding="utf-8") as f:
        for line in f:
            p.produce(topic, value=line.strip().encode("utf-8"))
            n += 1
            if n % rate_per_sec == 0:
                p.flush()
                time.sleep(1)  # throttle để mô phỏng dòng thời gian thực
    p.flush()
    print(f"Produced {n} events -> topic '{topic}'")


if __name__ == "__main__":
    produce(sys.argv[1] if len(sys.argv) > 1 else "output/streaming/events.jsonl")
