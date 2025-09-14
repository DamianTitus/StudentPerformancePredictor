import argparse
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from utils import load_dataset, build_preprocess_pipeline, FEATURE_COLS, TARGET_COL

def train_and_select_model(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    preprocessor = build_preprocess_pipeline()

    candidates = {
        "logreg": LogisticRegression(max_iter=200),
        "rf": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    best_name, best_model, best_acc = None, None, -1.0
    results = {}

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        results[name] = {"accuracy": acc, "f1": f1}
        if acc > best_acc:
            best_name, best_model, best_acc = name, pipe, acc

    return best_name, best_model, results

def main(args):
    df = load_dataset(args.data_csv)
    best_name, best_model, results = train_and_select_model(df)

    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "sp_predictor.joblib")
    joblib.dump(best_model, model_path)

    print("Results:", results)
    print("Best model:", best_name)
    print("Saved to:", model_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_csv", default="data/sample_students.csv")
    parser.add_argument("--model_dir", default="models")
    main(parser.parse_args())
