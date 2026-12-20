import os
from contextlib import contextmanager

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from tqdm.auto import tqdm

cur_dir = os.path.dirname(os.path.abspath(__file__))
training_data_path = os.path.join(
    cur_dir, "../sample-data/synthetic_financial_fraud_training.parquet"
)


def prepare_data(
    file_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Prepare the training and testing data from the given Parquet file."""

    df = pd.read_parquet(file_path)
    X = df.drop("isFraud", axis=1)
    y = df["isFraud"]
    return train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )


@contextmanager
def tqdm_joblib(tqdm_object):
    """Context manager to patch joblib to report into a tqdm progress bar."""

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


def train():
    """Train a RandomForestClassifier using K-Fold cross-validation and grid search."""

    X_train, X_test, y_train, y_test = prepare_data(training_data_path)
    rf = RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    numeric_columns = [
        "step",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    categorical_columns = ["type", "nameOrig", "nameDest"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), numeric_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ],
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", rf),
        ],
    )

    param_grid = {
        "classifier__n_estimators": [90, 150],
        "classifier__max_depth": [8, 15],
        "classifier__min_samples_split": [2, 10],
        "classifier__min_samples_leaf": [1, 4],
    }

    cv_folds = 5
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    total_fits = len(ParameterGrid(param_grid)) * cv_folds

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
    )

    with tqdm_joblib(
        tqdm(total=total_fits, desc="Model Training GridSearchCV fits")
    ) as _:
        grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Save the fitted preprocessor and classifier to artifacts directory
    fitted_preprocessor = best_model.named_steps["preprocessor"]
    joblib.dump(
        fitted_preprocessor,
        os.path.join(cur_dir, "../artifacts/preprocessor.joblib"),
        compress=3,
    )

    fitted_classifier = best_model.named_steps["classifier"]
    joblib.dump(
        fitted_classifier,
        os.path.join(cur_dir, "../artifacts/model.joblib"),
        compress=3,
    )

    print("Best Parameters:", grid_search.best_params_)
    print(f"Best CV PR-AUC: {grid_search.best_score_:.4f}")
    print(f"Test PR-AUC: {average_precision_score(y_test, y_proba):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    train()
