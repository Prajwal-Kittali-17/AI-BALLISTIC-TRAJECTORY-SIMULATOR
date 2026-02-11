"""Train a regression model to correct nominal physics trajectories.

Modeling approach:
- The physics simulator produces a nominal (x,y)(t) trajectory.
- Real-world trajectories deviate due to unmodeled effects (parameter drift, gusts, etc.).
- We learn residuals (dx, dy) as a function of scenario features + time:
    inputs: v0, angle, wind, drag_nominal, t
    targets: dx, dy
- During inference we simulate nominal physics, then add predicted residuals to produce
  an ML-corrected trajectory.

This keeps the model simple (sklearn) while being extensible.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "model"
PROCESSED_PATH = DATA_DIR / "processed_data.csv"
MODEL_PATH = MODEL_DIR / "trajectory_model.pkl"


FEATURE_COLS = ["v0_mps", "angle_deg", "wind_mps", "drag_coeff_nominal", "t_s"]
TARGET_COLS = ["dx_m", "dy_m"]


def build_model(random_seed: int) -> Pipeline:
    """Create a regression pipeline (scaler + multioutput RF)."""

    # Scaling is not strictly necessary for RandomForest, but keeping a transformer
    # makes it easy to swap models later (e.g., Ridge, SVR, XGBoost).
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_COLS),
        ],
        remainder="drop",
    )

    base = RandomForestRegressor(
        n_estimators=300,
        random_state=random_seed,
        n_jobs=-1,
        max_depth=None,
        min_samples_leaf=2,
    )

    model = MultiOutputRegressor(base)

    return Pipeline(
        steps=[
            ("pre", pre),
            ("model", model),
        ]
    )


def load_processed(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}. Run: python model/generate_data.py"
        )

    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Processed dataset missing columns: {missing}")

    return df.dropna(subset=FEATURE_COLS + TARGET_COLS).reset_index(drop=True)


def train_and_evaluate(df: pd.DataFrame, *, random_seed: int) -> Tuple[Pipeline, Dict[str, float]]:
    X = df[FEATURE_COLS]
    y = df[TARGET_COLS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_seed
    )

    pipe = build_model(random_seed=random_seed)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    mae_dx = mean_absolute_error(y_test["dx_m"], y_pred[:, 0])
    mae_dy = mean_absolute_error(y_test["dy_m"], y_pred[:, 1])

    metrics = {
        "mae_dx_m": float(mae_dx),
        "mae_dy_m": float(mae_dy),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    return pipe, metrics


def save_model(path: Path, pipe: Pipeline, *, metadata: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "pipeline": pipe,
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "metadata": metadata,
    }

    with path.open("wb") as f:
        pickle.dump(payload, f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ML residual correction model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--in", dest="in_path", type=str, default=str(PROCESSED_PATH), help="Processed CSV")
    parser.add_argument("--out", dest="out_path", type=str, default=str(MODEL_PATH), help="Model output path")
    args = parser.parse_args()

    df = load_processed(Path(args.in_path))
    pipe, metrics = train_and_evaluate(df, random_seed=args.seed)

    save_model(
        Path(args.out_path),
        pipe,
        metadata={
            "random_seed": args.seed,
            "metrics": metrics,
        },
    )

    print("Training complete")
    print(metrics)
    print(f"Saved model to: {args.out_path}")


if __name__ == "__main__":
    main()
