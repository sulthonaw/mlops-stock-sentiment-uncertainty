"""Automated testing script for MLflow Model Serving & Docker Compose replicas.

Supports two verification modes:
1. --mode mlflow  : Tests native `mlflow models serve` endpoint (/invocations) on port 5001.
2. --mode compose : Tests Docker Compose horizontal scaling replicas (/health and /predict)
                    across ports 8000, 8001, 8002 (or custom port list).
"""

import argparse
import json
import sys
import time
from typing import List, Optional

import requests


SAMPLE_TEXTS = [
    "BBCA mencatatkan rekor laba bersih tertinggi sepanjang sejarah dan siap bagi dividen jumbo.",
    "Saham TLKM anjlok parah menembus support psikologis akibat aksi jual asing.",
    "IHSG ditutup stagnan cenderung konsolidasi menanti rilis suku bunga Bank Indonesia.",
]


def test_mlflow_serve(host: str = "127.0.0.1", port: int = 5001) -> bool:
    """Send test prediction request to MLflow native /invocations endpoint."""
    base_url = f"http://{host}:{port}"
    ping_url = f"{base_url}/ping"
    invocations_url = f"{base_url}/invocations"

    print("=" * 75)
    print(f"[TEST] MLflow Native Model Serving -> {invocations_url}")
    print("=" * 75)

    try:
        ping_resp = requests.get(ping_url, timeout=5)
        print(f"Health Check (/ping) : HTTP {ping_resp.status_code}")
    except Exception as exc:
        print(f"[ERROR] Cannot reach MLflow serving at {base_url}: {exc}")
        return False

    payload = {"inputs": SAMPLE_TEXTS}
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            invocations_url,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=15,
        )
        latency_ms = (time.perf_counter() - t0) * 1000
    except Exception as exc:
        print(f"[ERROR] Request failed: {exc}")
        return False

    print(f"HTTP Status          : {resp.status_code}")
    print(f"Total Latency        : {latency_ms:.2f} ms")
    print(f"Request Payload      : {json.dumps(payload, indent=2, ensure_ascii=False)}")

    if resp.status_code != 200:
        print(f"[FAILED] Response body: {resp.text}")
        return False

    result = resp.json()
    print(f"Response Output      : {json.dumps(result, indent=2, ensure_ascii=False)}")
    print("[SUCCESS] MLflow native /invocations endpoint responded properly!\n")
    return True


def test_compose_replicas(host: str = "127.0.0.1", ports: Optional[List[int]] = None) -> bool:
    """Verify health and prediction responses across scaled Docker Compose replicas."""
    if ports is None:
        ports = [8000, 8001, 8002]

    print("=" * 75)
    print(f"[TEST] Docker Compose Horizontal Scaling Replicas -> Ports {ports}")
    print("=" * 75)

    all_ok = True
    payload = {"texts": SAMPLE_TEXTS, "clean_text": True}

    for idx, port in enumerate(ports, 1):
        base_url = f"http://{host}:{port}"
        print(f"\n--- Replica #{idx} ({base_url}) ---")

        try:
            h_resp = requests.get(f"{base_url}/health", timeout=5)
            print(f"  /health  -> HTTP {h_resp.status_code} | {h_resp.json()}")
            if h_resp.status_code != 200:
                all_ok = False
                continue

            t0 = time.perf_counter()
            p_resp = requests.post(
                f"{base_url}/predict",
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=15,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            print(f"  /predict -> HTTP {p_resp.status_code} | Latency: {latency_ms:.2f} ms")

            if p_resp.status_code == 200:
                preds = [item["predicted_sentiment"] for item in p_resp.json()["predictions"]]
                print(f"  Predictions: {preds}")
            else:
                print(f"  [FAILED] {p_resp.text}")
                all_ok = False
        except Exception as exc:
            print(f"  [ERROR] Replica on port {port} unreachable: {exc}")
            all_ok = False

    print("\n" + "=" * 75)
    if all_ok:
        print(f"[SUCCESS] All {len(ports)} replicas are healthy and serving predictions!")
    else:
        print("[FAILED] One or more replicas failed verification.")
    print("=" * 75)
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Test MLflow Serving & Docker Compose Replicas")
    parser.add_argument(
        "--mode",
        type=str,
        default="mlflow",
        choices=["mlflow", "compose"],
        help="Target mode: 'mlflow' (port 5001) or 'compose' (ports 8000-8002)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Target host")
    parser.add_argument("--port", type=int, default=5001, help="Port for mlflow mode")
    parser.add_argument(
        "--ports",
        type=int,
        nargs="+",
        default=[8000, 8001, 8002],
        help="List of ports for compose replica mode",
    )

    args = parser.parse_args()

    if args.mode == "mlflow":
        ok = test_mlflow_serve(host=args.host, port=args.port)
    else:
        ok = test_compose_replicas(host=args.host, ports=args.ports)

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
