import pandas as pd
import pytest

import app.main as main_module


def test_create_app_raises_for_invalid_model_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline_df = pd.DataFrame(
        [
            {
                "step": 1,
                "type": "PAYMENT",
                "amount": 10.0,
                "nameOrig": "C1",
                "oldbalanceOrg": 100.0,
                "newbalanceOrig": 90.0,
                "nameDest": "M1",
                "oldbalanceDest": 50.0,
                "newbalanceDest": 60.0,
                "isFraud": 0,
            }
        ]
    )

    def fake_read_parquet(_path):
        return baseline_df

    def fake_load_model(_path):
        raise ValueError("Invalid model artifact")

    monkeypatch.setattr(main_module.pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr(main_module, "load_model", fake_load_model)

    with pytest.raises(ValueError, match="Invalid model artifact"):
        main_module.create_app()
