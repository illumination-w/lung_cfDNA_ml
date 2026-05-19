"""
Logistic Regression 基线模型
作为 XGBoost 的对照
"""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X_FILE = Path("outputs/X_matrix.parquet")
Y_FILE = Path("outputs/labels.csv")
MODEL_FILE = Path("outputs/best_logreg.joblib")


def main():
    print("=" * 70)
    print("Logistic Regression 基线训练")
    print("=" * 70)
    
    X = pd.read_parquet(X_FILE)
    y = pd.read_csv(Y_FILE, index_col=0).iloc[:, 0].astype(int)
    y = y.loc[X.index]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold()),
        ("select", SelectKBest(score_func=f_classif, k=300)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=5000, solver="liblinear"
        ))
    ])
    
    param_grid = {
        "select__k": [100, 300, 500],
        "clf__penalty": ["l1", "l2"],
        "clf__C": [0.01, 0.1, 1, 10]
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid = GridSearchCV(
        pipe, param_grid, scoring="roc_auc",
        cv=cv, refit=True, n_jobs=-1, verbose=1
    )
    grid.fit(X_train, y_train)
    
    print(f"\nBest params: {grid.best_params_}")
    print(f"Best CV AUC: {grid.best_score_:.4f}")
    
    joblib.dump(grid.best_estimator_, MODEL_FILE)
    print(f"[保存] {MODEL_FILE}")


if __name__ == "__main__":
    main()