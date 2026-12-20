import argparse
import json
import sys
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT_DIR / "sample-data" / "synthetic_financial_fraud_demo.parquet"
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
NON_FRAUD_SAMPLE_SIZE = 180000
FRAUD_SAMPLE_SIZE = 500
RANDOM_STATE = 42


def _post_json(
    base_url: str, endpoint: str, payload: dict[str, object], timeout: int
) -> dict[str, object]:
    """Send a POST request with JSON payload to the specified endpoint.

    Args:
        base_url (str): Base URL of the service.
        endpoint (str): API endpoint to send the request to.
        payload (dict[str, object]): JSON payload to send.
        timeout (int): HTTP timeout in seconds.

    Returns:
        dict[str, object]: JSON response from the server.

    Raises:
        RuntimeError: If the request fails or the server is unreachable.
    """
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


def _load_transactions(dataset_path: Path) -> list[dict[str, object]]:
    df = pd.read_parquet(dataset_path)
    if df.empty:
        raise ValueError(f"No data found in {dataset_path}")

    non_fraud_df = df[df["isFraud"] == 0]
    fraud_df = df[df["isFraud"] == 1]

    if len(non_fraud_df) < NON_FRAUD_SAMPLE_SIZE:
        raise ValueError(
            f"Dataset has only {len(non_fraud_df)} non-fraud rows; {NON_FRAUD_SAMPLE_SIZE} required."
        )
    if len(fraud_df) < FRAUD_SAMPLE_SIZE:
        raise ValueError(
            f"Dataset has only {len(fraud_df)} fraud rows; {FRAUD_SAMPLE_SIZE} required."
        )

    sampled_df = pd.concat(
        [
            non_fraud_df.sample(n=NON_FRAUD_SAMPLE_SIZE, random_state=RANDOM_STATE),
            fraud_df.sample(n=FRAUD_SAMPLE_SIZE, random_state=RANDOM_STATE),
        ],
        ignore_index=True,
    ).sample(frac=1, random_state=RANDOM_STATE, ignore_index=True)

    rows = sampled_df.to_dict(orient="records")
    transactions: list[dict[str, object]] = []
    for row in rows:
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
            "actual_is_fraud": int(row["isFraud"]),
        }
        transactions.append(transaction)
    return transactions


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Send sample requests to /predict/batch and /monitor/run endpoints."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the FastAPI service.",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Path to Parquet file containing transaction data.",
    )
    parser.add_argument(
        "--timeout", type=int, default=30, help="HTTP timeout in seconds."
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset).expanduser().resolve()
    transactions_with_labels = _load_transactions(dataset_path)
    transactions = [
        {key: value for key, value in item.items() if key in FEATURE_COLUMNS}
        for item in transactions_with_labels
    ]

    predict_payload = {"transactions": transactions}

    batch_id = f"demo-normal-{uuid.uuid4()}"
    monitor_payload = {
        "batch_id": batch_id,
        "transactions": transactions_with_labels,
    }

    print("Sending POST /predict/batch ...")
    predict_response = _post_json(
        args.base_url, "/predict/batch", predict_payload, args.timeout
    )
    print("Sample prediction response:")
    print(json.dumps(predict_response["predictions"][:10], indent=2))

    print("\nSending POST /monitor/run ...")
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
