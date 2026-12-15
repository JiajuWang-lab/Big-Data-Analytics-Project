                                                                                   
from pathlib import Path
import hashlib
import json
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/collisions.parquet'
OUT = ROOT / 'data/processed/splits'
AUDIT = ROOT / 'results/tables/split'
FEATURES = ['C_MNTH', 'C_WDAY', 'C_HOUR', 'C_VEHS', 'C_CONF',
            'C_RCFG', 'C_WTHR', 'C_RSUR', 'C_RALN', 'C_TRAF']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    df = pd.read_parquet(SOURCE)
    assert df['C_CASE'].is_unique and df['C_CASE'].ne('').all()
    assert df['fatal'].notna().all() and set(df['fatal'].unique()) == {0, 1}
    assert df['C_YEAR'].nunique() == 1
    assert all(pd.api.types.is_string_dtype(df[c]) for c in FEATURES)
    contract = {
        'target': 'fatal', 'identifier': 'C_CASE', 'features': FEATURES,
        'categorical_features': FEATURES,
        'excluded_fields': {'C_CASE': 'identifier; never a predictor',
                            'C_SEV': 'source of outcome; target leakage',
                            'C_YEAR': 'constant year',
                            'fatal': 'target; never a predictor',
                            'P_ISEV': 'person injury outcome; target leakage'},
        'preprocessing': 'Preserve codes. Fit encoding, imputation, rare-category pooling and feature selection only within training folds. Treat codes as categories in baseline.',
        'evaluation': 'Tune models and thresholds using training validation only. Evaluate test set once after fixing pipeline.',
        'target_verification': 'Inherited mapping: C_SEV 1 -> fatal 1; 2 -> fatal 0. Official dictionary confirmation still pending; see collision build/build metadata.json.',
    }
    train, test = train_test_split(df, test_size=.2, stratify=df['fatal'],
                                   random_state=42)
    train = train.sort_values('C_CASE').reset_index(drop=True)
    test = test.sort_values('C_CASE').reset_index(drop=True)
    assert not set(train['C_CASE']) & set(test['C_CASE'])
    assert set(train['C_CASE']) | set(test['C_CASE']) == set(df['C_CASE'])
                                                                              
    model_columns = ['C_CASE'] + FEATURES + ['fatal']
    summary = []
    for name, part in [('train', train), ('test', test)]:
        path = OUT / f'{name}.parquet'
        expected = part[model_columns]
        if path.exists():
                                                               
            pd.testing.assert_frame_equal(pd.read_parquet(path), expected)
        else:
            expected.to_parquet(path, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(path), expected)
        part[['C_CASE']].to_csv(OUT / f'{name} case ids.csv', index=False)
        summary.append({'split': name, 'collisions': len(part),
                        'fatal_collisions': int(part['fatal'].sum()),
                        'nonfatal_injury_collisions': int(part['fatal'].eq(0).sum()),
                        'fatal_share_percent': float(part['fatal'].mean()*100)})
                                                                   
    repeat_train, repeat_test = train_test_split(
        df, test_size=.2, stratify=df['fatal'], random_state=42)
    assert set(repeat_train['C_CASE']) == set(train['C_CASE'])
    assert set(repeat_test['C_CASE']) == set(test['C_CASE'])
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == digest
    (OUT / 'feature config.json').write_text(
        json.dumps(contract, indent=2), encoding='utf-8')
    pd.DataFrame(summary).to_csv(AUDIT / 'split summary.csv', index=False)
    manifest = {'input_sha256': digest, 'random_state': 42, 'test_size': .2,
                'stratify': 'fatal', 'train_test_overlap': 0,
                'all_collisions_accounted_for': True, 'repeatability_verified': True,
                'source_unchanged': True, 'summary': summary,
                'file_sha256': {name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
                                for name in ['train.parquet', 'test.parquet',
                                             'train case ids.csv', 'test case ids.csv',
                                             'feature config.json']}}
    (AUDIT / 'split manifest.json').write_text(json.dumps(manifest, indent=2),
                                             encoding='utf-8')
    (AUDIT / 'README.md').write_text(
        '# Frozen collision split\n\nCollision-level stratified allocation uses 80% training, 20% testing and random seed 42. Files in data/processed/splits contain collision IDs, ten predictors and the fatal target. Select X using the features allowlist in feature config.json. Never include C_CASE or fatal in X. Read saved identifiers as strings.\n\nNo model or encoder is fitted by this script. Full-data descriptive exploration preceded modelling. Fit preprocessing inside training folds and do not select models, thresholds or features using test outcomes. Official label verification remains pending. Changes to labels or samples require an explicitly versioned split rather than silent replacement.\n', encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
    print('Verified disjoint IDs, complete coverage, reproducibility and unchanged source.')


if __name__ == '__main__':
    main()
