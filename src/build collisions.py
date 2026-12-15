                                                                              
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/raw/2019 dataset en.csv'
OUTPUT = ROOT / 'data/processed'
AUDIT = ROOT / 'results/tables/collision build'
FIELDS = ['C_CASE', 'C_YEAR', 'C_MNTH', 'C_WDAY', 'C_HOUR',
          'C_VEHS', 'C_CONF', 'C_RCFG', 'C_WTHR', 'C_RSUR',
          'C_RALN', 'C_TRAF', 'C_SEV']
TARGET_MAP = {'1': 1, '2': 0}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    raw = pd.read_csv(SOURCE, dtype='string', keep_default_na=False,
                      encoding='utf-8-sig')
    missing = set(FIELDS) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing fields: {sorted(missing)}')
    data = raw[FIELDS].apply(lambda col: col.str.strip())
    blank = data['C_CASE'].eq('')
    raw.loc[blank].to_csv(AUDIT / 'missing case id rows.csv', index=False)
    valid = data.loc[~blank]
    distinct = valid.groupby('C_CASE')[FIELDS[1:]].nunique(dropna=False)
    conflicts = distinct.gt(1)
    bad_ids = conflicts.index[conflicts.any(axis=1)]
    conflicts.sum().rename('conflicting_cases').rename_axis('column').to_csv(
        AUDIT / 'collision consistency.csv')
    details = pd.Series(
        [', '.join(conflicts.columns[conflicts.loc[case_id]])
         for case_id in bad_ids], index=bad_ids, dtype='string')
    details.rename('conflicting_fields').to_csv(AUDIT / 'conflicting cases.csv')
    raw.loc[data['C_CASE'].isin(bad_ids)].to_csv(
        AUDIT / 'conflicting case raw rows.csv', index=False)
    result = (valid.loc[~valid['C_CASE'].isin(bad_ids)]
              .drop_duplicates('C_CASE').sort_values('C_CASE')
              .reset_index(drop=True))
    result['fatal'] = result['C_SEV'].map(TARGET_MAP).astype('Int64')
    result.loc[result['fatal'].isna()].to_csv(
        AUDIT / 'unmapped severity cases.csv', index=False)
    assert result['C_CASE'].is_unique
    assert result['C_CASE'].ne('').all()
    assert len(result) == valid['C_CASE'].nunique() - len(bad_ids)
    result.to_parquet(OUTPUT / 'collisions.parquet', index=False)
    result.to_csv(OUTPUT / 'collisions.csv', index=False, encoding='utf-8-sig')
                                                                         
    pd.testing.assert_frame_equal(
        result, pd.read_parquet(OUTPUT / 'collisions.parquet'))
    csv_copy = pd.read_csv(OUTPUT / 'collisions.csv', dtype='string',
                           keep_default_na=False, encoding='utf-8-sig')
    pd.testing.assert_frame_equal(result[FIELDS], csv_copy[FIELDS])
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == source_hash
    summary = {
        'raw_rows': len(raw), 'missing_case_id_rows': int(blank.sum()),
        'original_distinct_nonblank_cases': int(valid['C_CASE'].nunique()),
        'quarantined_conflicting_cases': len(bad_ids),
        'output_collision_rows': len(result),
        'fatal_cases': int(result['fatal'].eq(1).sum()),
        'nonfatal_injury_cases': int(result['fatal'].eq(0).sum()),
        'unmapped_severity_cases': int(result['fatal'].isna().sum()),
    }
    pd.DataFrame(summary.items(), columns=['item', 'value']).to_csv(
        AUDIT / 'build summary.csv', index=False)
    result.groupby(['C_SEV', 'fatal'], dropna=False).size().rename(
        'collisions').to_csv(AUDIT / 'severity counts.csv')
    metadata = {
        'input': str(SOURCE.relative_to(ROOT)), 'input_sha256': source_hash,
        'unit': 'one row per C_CASE; source contains 2019 only',
        'normalization': 'strip surrounding whitespace; preserve categorical codes',
        'conflict_policy': 'quarantine entire case if any selected collision field differs',
        'fatal_mapping': TARGET_MAP,
        'label_meaning': {'1': 'at least one fatality', '0': 'non-fatal injury collision'},
        'mapping_source': 'https://rstudio-pubs-static.s3.amazonaws.com/410520_4d356218b7444c4c8f292fafdaf693f6.html',
        'verification_status': 'Secondary coding reference checked; official dictionary confirmation pending (official portal inaccessible).',
        'model_notes': 'Exclude C_CASE, C_SEV and constant C_YEAR from predictors; unknown labels require investigation before modelling.',
        'summary': summary,
    }
    (AUDIT / 'build metadata.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('Saved CSV, Parquet, audit tables and metadata. Source unchanged.')


if __name__ == '__main__':
    main()
