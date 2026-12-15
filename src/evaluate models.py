                                                                               
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score, balanced_accuracy_score,
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'results/models'
SPLITS = ROOT / 'data/processed/splits'
TABLES = ROOT / 'results/tables/evaluation'
FIGURES = ROOT / 'results/figures/evaluation'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if (TABLES / 'evaluation manifest.json').exists():
        raise RuntimeError('Evaluation already exists. Review saved results rather than repeatedly evaluating.')
    meta = json.loads((MODELS / 'training metadata.json').read_text())
    split = json.loads((ROOT / 'results/tables/split/split manifest.json').read_text())
    assert digest(SPLITS / 'test.parquet') == split['file_sha256']['test.parquet']
    test = pd.read_parquet(SPLITS / 'test.parquet')
    assert test['C_CASE'].is_unique
    X = test[meta['features']].astype(str)
    y = test['fatal'].astype(int).to_numpy()
    predictions = test[['C_CASE', 'fatal']].copy()
    scores, summary = {}, []
    fig_cm, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    for ax, (name, settings) in zip(axes, meta['models'].items()):
        path = MODELS / f'{name.replace(chr(95), chr(32))}.joblib'
        assert digest(path) == settings['model_sha256']
        model = joblib.load(path)
        positive_index = list(model.classes_).index(1)
        score = model.predict_proba(X)[:, positive_index]
        assert np.isfinite(score).all()
        pred = (score >= settings['threshold']).astype(int)
        scores[name] = score
        predictions[f'{name}_score'] = score
        predictions[f'{name}_prediction'] = pred
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        summary.append({
            'model': name, 'threshold': settings['threshold'],
            'test_collisions': len(y), 'fatal_support': int(y.sum()),
            'positive_prevalence': float(y.mean()),
            'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0),
            'f1': f1_score(y, pred, zero_division=0),
            'average_precision': average_precision_score(y, score),
            'roc_auc': roc_auc_score(y, score),
            'macro_f1': f1_score(y, pred, average='macro', zero_division=0),
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'accuracy': accuracy_score(y, pred),
            'true_negative': int(tn), 'false_positive': int(fp),
            'false_negative': int(fn), 'true_positive': int(tp)})
        ConfusionMatrixDisplay(confusion_matrix(y, pred, labels=[0, 1]),
            display_labels=['Non-fatal', 'Fatal']).plot(ax=ax, colorbar=False,
            cmap='Blues', values_format='d')
        ax.set_title(name.replace('_', ' ').title())
        precision, recall, thresholds = precision_recall_curve(y, score)
        pd.DataFrame({'recall': recall, 'precision': precision,
                      'threshold': np.r_[thresholds, np.nan]}).to_csv(
            TABLES / f'{name.replace(chr(95), chr(32))} pr curve.csv', index=False)
                                                                   
        ax_pr.step(recall, precision, where='post',
                   label=f'{name} (AP={summary[-1]["average_precision"]:.4f})')
        assert digest(path) == settings['model_sha256']
    result = pd.DataFrame(summary)
    predictions.to_parquet(TABLES / 'test predictions.parquet', index=False)
    result.to_csv(TABLES / 'test metrics.csv', index=False)
    fig_cm.suptitle('Held-out test set | fixed threshold 0.5 | rows: actual, columns: predicted')
    fig_cm.tight_layout()
    fig_cm.savefig(FIGURES / 'confusion matrices.png', dpi=160)
    plt.close(fig_cm)
    ax_pr.axhline(y.mean(), linestyle='--', color='gray',
                  label=f'Prevalence baseline ({y.mean():.2%})')
    ax_pr.set(xlabel='Recall (fatal class)', ylabel='Precision (fatal class)',
               title='Held-out test precision-recall curves', xlim=(0, 1), ylim=(0, 1.02))
    ax_pr.legend(fontsize=8)
    fig_pr.tight_layout()
    fig_pr.savefig(FIGURES / 'precision recall curves.png', dpi=160)
    plt.close(fig_pr)
    print(result.to_string(index=False), flush=True)

                                                                                  
                                                                              
    rng = np.random.default_rng(42)
    samples = []
    for iteration in range(300):
        ids = rng.integers(0, len(y), size=len(y))
        yy = y[ids]
        if len(np.unique(yy)) < 2:
            continue
        row = {'iteration': iteration}
        for name, score in scores.items():
            row[name] = average_precision_score(yy, score[ids])
        row['rf_minus_lr'] = row['random_forest'] - row['logistic_regression']
        samples.append(row)
    boot = pd.DataFrame(samples)
    boot.to_csv(TABLES / 'paired bootstrap ap samples.csv', index=False)
    ci = []
    for name in scores:
        lower, upper = boot[name].quantile([.025, .975])
        ci.append({'comparison': name, 'estimate': float(result.loc[result.model.eq(name), 'average_precision'].iloc[0]),
                   'lower_95': lower, 'upper_95': upper})
    lower, upper = boot['rf_minus_lr'].quantile([.025, .975])
    difference = (result.set_index('model').loc['random_forest', 'average_precision']
                  - result.set_index('model').loc['logistic_regression', 'average_precision'])
    ci.append({'comparison': 'rf_minus_lr', 'estimate': difference,
               'lower_95': lower, 'upper_95': upper})
    pd.DataFrame(ci).to_csv(TABLES / 'ap bootstrap intervals.csv', index=False)
    assert digest(SPLITS / 'test.parquet') == split['file_sha256']['test.parquet']
    notes = f'''# Held-out model evaluation

Test collisions: {len(y):,}; fatal cases: {int(y.sum()):,}; prevalence: {y.mean():.2%}.

Models, parameters and threshold 0.5 were fixed before evaluation. No fitting or test-based tuning occurs here. Precision is recorded as zero when no positive predictions exist. AP uses prevalence as the uninformative ranking reference. Class-weighted forest scores are uncalibrated and should not be interpreted as actual fatality probabilities.

The paired collision bootstrap uses 300 replicates and reports 95% percentile intervals. It captures test-sample uncertainty conditional on fitted models, excluding retraining and provenance uncertainty. RF minus LR AP: {difference:.6f}; interval: [{lower:.6f}, {upper:.6f}].

Full-data descriptive exploration preceded model evaluation. Official label confirmation remains pending. Results do not establish causal effects or future-year performance. Later threshold changes constitute additional experiments using an already evaluated test set.
'''
    (TABLES / 'README.md').write_text(notes, encoding='utf-8')
    (TABLES / 'evaluation manifest.json').write_text(json.dumps({
        'test_sha256': digest(SPLITS / 'test.parquet'),
        'training_metadata_sha256': digest(MODELS / 'training metadata.json'),
        'models_refitted': False, 'thresholds_changed': False,
        'bootstrap_replicates': len(boot), 'bootstrap_seed': 42,
        'summary': summary}, indent=2), encoding='utf-8')
    print('Evaluation, figures and paired-bootstrap intervals saved.', flush=True)


if __name__ == '__main__':
    main()
