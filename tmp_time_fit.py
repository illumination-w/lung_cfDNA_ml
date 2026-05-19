from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from xgboost import XGBClassifier
import time
X = pd.read_parquet(Path('outputs/X_matrix.parquet'))
y = pd.read_csv(Path('outputs/labels.csv'), index_col=0).iloc[:,0]
y = y.loc[X.index].astype(int)
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scale_pos_weight = (y_train==0).sum() / max((y_train==1).sum(),1)
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('var', VarianceThreshold()),
    ('select', SelectKBest(score_func=f_classif, k=300)),
    ('clf', XGBClassifier(objective='binary:logistic', eval_metric='auc', tree_method='hist', random_state=42, n_jobs=4, scale_pos_weight=scale_pos_weight))
])
start = time.time()
pipe.fit(X_train, y_train)
print('fit seconds', time.time() - start)
