import argparse
import json
import sys
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DRIFT_DATASET = ROOT_DIR / "sample-data" / "synthetic_financial_fraud_drifted.parquet"
FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
]


def _post_json(
    base_url: str, endpoint: str, payload: dict[str, object], timeout: int
) -> dict[str, object]:
    url = f"{base_url.rstrip('/')}{endpoint}"
    request = Request(
        url=url,
        method="POST",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload).encode("utf-8"),
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Request failed [{exc.code}] {url}: {response_body}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Could not connect to {url}: {exc.reason}") from exc


def _load_transactions(dataset_path: Path, sample_size: int) -> list[dict[str, object]]:
    df = pd.read_parquet(dataset_path)
    if df.empty:
        raise ValueError(f"No data found in {dataset_path}")

    missing_columns = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    sampled_df = df.sample(
        n=min(sample_size, len(df)),
        random_state=42,
        replace=False,
        ignore_index=True,
    )

    has_labels = "isFraud" in sampled_df.columns
    transactions: list[dict[str, object]] = []
    for row in sampled_df.to_dict(orient="records"):
        transaction = {
            "step": int(row["step"]),
            "type": row["type"],
            "amount": float(row["amount"]),
            "nameOrig": row["nameOrig"],
            "oldbalanceOrg": float(row["oldbalanceOrg"]),
            "newbalanceOrig": float(row["newbalanceOrig"]),
            "nameDest": row["nameDest"],
            "oldbalanceDest": float(row["oldbalanceDest"]),
            "newbalanceDest": float(row["newbalanceDest"]),
        }
        if has_labels:
            transaction["actual_is_fraud"] = int(row["isFraud"])
        transactions.append(transaction)
    return transactions


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Send a drifted batch to /monitor/run to test feature-drift detection."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the FastAPI service.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100000,
        help="Number of rows to send to /monitor/run (capped by dataset size).",
    )
    parser.add_argument(
        "--timeout", type=int, default=30, help="HTTP timeout in seconds."
    )
    args = parser.parse_args()

    if args.sample_size < 1:
        raise ValueError("--sample-size must be greater than 0.")

    dataset_path = Path(str(DRIFT_DATASET)).expanduser().resolve()
    transactions = _load_transactions(dataset_path, args.sample_size)
    batch_id = f"demo-drifted-{uuid.uuid4()}"
    monitor_payload = {"batch_id": batch_id, "transactions": transactions}

    print("\nSending POST /monitor/run with drifted batch ...")
    monitor_response = _post_json(
        args.base_url, "/monitor/run", monitor_payload, args.timeout
    )
    shown_response = {
        "batch_id": monitor_response.get("batch_id"),
        "created_at": monitor_response.get("created_at"),
        "sample_size": monitor_response.get("sample_size"),
        "csi": monitor_response.get("csi"),
    }
    print(json.dumps(shown_response, indent=2))

    psi_value = monitor_response.get("psi", {}).get("value")
    csi_value = monitor_response.get("csi", {}).get("average_value")
    level = monitor_response.get("csi", {}).get("level")
    print(f"\nDrift summary: batch_id={batch_id} psi={psi_value} csi={csi_value} level={level}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
