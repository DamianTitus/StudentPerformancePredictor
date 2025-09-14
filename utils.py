import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

FEATURE_COLS = ["attendance","ia1","ia2","ia3","assignment_avg","activity_score"]
TARGET_COL = "final_grade"  # Multi-class classification

def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    expected = set(FEATURE_COLS + [TARGET_COL, "final_score"])
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")
    return df

def build_preprocess_pipeline():
    numeric_features = FEATURE_COLS
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
        ],
        remainder="drop"
    )
    return preprocessor
