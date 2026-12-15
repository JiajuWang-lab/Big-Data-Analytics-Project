from pathlib import Path
import hashlib
import json
import platform
import time
import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / 'data/processed/splits'
OUT = ROOT / 'results/models'
TABLES = ROOT / 'results/tables/models'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / 'results/tables/split/split manifest.json').read_text(encoding='utf-8'))
    for name in ['train.parquet', 'feature config.json']:
        if digest(SPLITS / name) != manifest['file_sha256'][name]:
            raise ValueError(f'Frozen input changed: {name}')
    config = json.loads((SPLITS / 'feature config.json').read_text(encoding='utf-8'))
    train = pd.read_parquet(SPLITS / 'train.parquet')
    features = config['features']
    assert not set(features) & {'C_CASE', 'C_SEV', 'C_YEAR', 'fatal', 'P_ISEV'}
    assert train['C_CASE'].is_unique
    X = train[features].astype(str)
    y = train['fatal'].astype(int)
    assert y.notna().all() and set(y.unique()) == {0, 1}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_rows = []
    membership = []
    for fold, (fit, val) in enumerate(cv.split(X, y), 1):
        assert not set(fit) & set(val)
        fold_rows.append({'fold': fold, 'fit_rows': len(fit),
                          'validation_rows': len(val),
                          'fit_fatal': int(y.iloc[fit].sum()),
                          'validation_fatal': int(y.iloc[val].sum())})
        membership.extend({'C_CASE': case, 'validation_fold': fold}
                          for case in train.iloc[val]['C_CASE'])
    pd.DataFrame(fold_rows).to_csv(TABLES / 'cv fold summary.csv', index=False)
    pd.DataFrame(membership).to_csv(TABLES / 'cv fold membership.csv', index=False)
    scoring = {'average_precision': 'average_precision', 'roc_auc': 'roc_auc',
               'precision': 'precision', 'recall': 'recall', 'f1': 'f1',
               'balanced_accuracy': 'balanced_accuracy'}
    specs = [
        ('dummy', DummyClassifier(strategy='most_frequent'), {}),
        ('logistic_regression', LogisticRegression(max_iter=3000, solver='liblinear',
                                                   random_state=42),
         {'classifier__C': [.1, 1.0], 'classifier__class_weight': [None, 'balanced']}),
        ('random_forest', RandomForestClassifier(n_estimators=100, n_jobs=1,
                                                 random_state=42),
         {'classifier__max_depth': [12, 24],
          'classifier__min_samples_leaf': [5, 20],
          'classifier__class_weight': [None, 'balanced']}),
    ]
    summary = []
    settings = {}
    for name, classifier, grid in specs:
        print(f'Starting {name}: training-only five-fold CV', flush=True)
        filename = name.replace('_', ' ')
        pipeline = Pipeline([
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=True)),
            ('classifier', classifier)])
        search = GridSearchCV(pipeline, grid, scoring=scoring, refit='average_precision',
                              cv=cv, n_jobs=2, pre_dispatch=2, error_score='raise',
                              return_train_score=False)
        start = time.perf_counter()
        with threadpool_limits(limits=1):
            search.fit(X, y)
        results = pd.DataFrame(search.cv_results_)
        results.to_csv(TABLES / f'{filename} cv results.csv', index=False)
        joblib.dump(search.best_estimator_, OUT / f'{filename}.joblib', compress=3)
        best = search.best_index_
        row = {'model': name, 'candidates': len(results),
               'training_seconds': time.perf_counter()-start,
               'best_params': json.dumps(search.best_params_)}
        for metric in scoring:
            row[f'cv_mean_{metric}'] = float(results.loc[best, f'mean_test_{metric}'])
            row[f'cv_std_{metric}'] = float(results.loc[best, f'std_test_{metric}'])
        summary.append(row)
        settings[name] = {'best_params': search.best_params_,
                          'threshold': .5,
                          'model_sha256': digest(OUT / f'{filename}.joblib')}
        pd.DataFrame(summary).to_csv(TABLES / 'cv model comparison.csv', index=False)
        print(f'Finished {name}; CV AP={search.best_score_:.6f}', flush=True)
    metadata = {'selection_metric': 'mean validation average precision',
                'cv_folds': 5, 'random_state': 42, 'features': features,
                'train_rows': len(train), 'train_fatal': int(y.sum()),
                'positive_prevalence_ap_baseline': float(y.mean()),
                'test_set_loaded': False, 'threshold_policy': 'fixed 0.5; no threshold tuning',
                'input_sha256': digest(SPLITS / 'train.parquet'),
                'python': platform.python_version(), 'sklearn': sklearn.__version__,
                'models': settings, 'label_verification': config['target_verification']}
    (OUT / 'training metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (TABLES / 'README.md').write_text(
        '# Model training\n\n'
        'Dummy uses the majority class. Logistic regression searches four configurations; '
        'random forest searches eight configurations with 100 trees each. '
        'All models use the same training-only stratified five-fold splits. '
        'Mean validation average precision selects parameters, followed by refitting on all training data. '
        'One-hot encoding is fitted inside each pipeline and ignores unseen categories.\n\n'
        'The comparison table contains cross-validation scores, not test scores. '
        'Classification metrics use the fixed threshold 0.5; no threshold tuning is performed. '
        'The test set is not loaded. Full-data descriptive exploration preceded modelling. '
        'Official dictionary confirmation remains pending.\n', encoding='utf-8')
    assert digest(SPLITS / 'train.parquet') == manifest['file_sha256']['train.parquet']
    print(pd.DataFrame(summary)[['model', 'cv_mean_average_precision',
                                 'cv_mean_recall', 'cv_mean_precision', 'cv_mean_f1']].to_string(index=False))


if __name__ == '__main__':
    main()
