                                                                         
from pathlib import Path
import hashlib
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/collisions.parquet'
TABLES = ROOT / 'results/tables/descriptive'
FIGURES = ROOT / 'results/figures/descriptive'


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    df = pd.read_parquet(SOURCE)
    assert df['C_CASE'].is_unique and df['C_CASE'].ne('').all()
    assert df['fatal'].notna().all() and df['fatal'].isin([0, 1]).all()
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 140})
    n, fatal = len(df), int(df['fatal'].sum())
    overview = {'collisions': n, 'fatal_collisions': fatal,
                'nonfatal_injury_collisions': n - fatal,
                'fatal_share_percent': fatal / n * 100}
    pd.DataFrame(overview.items(), columns=['metric', 'value']).to_csv(
        TABLES / 'overview.csv', index=False, encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(['Non-fatal injury', 'Fatal'], [n-fatal, fatal],
                  color=['#3977A8', '#D85B48'])
    ax.bar_label(bars, labels=[f'{n-fatal:,}', f'{fatal:,}'], padding=4)
    ax.set(ylabel='Collisions', title='2019 recorded collision severity')
    ax.set_ylim(0, (n-fatal)*1.15)
    fig.text(.5, .02, f'One row per collision | Fatal share: {fatal/n:.2%}',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(FIGURES / '01 severity.png')
    plt.close(fig)

    specs = [('C_MNTH', '02 month', 'Month', '2019 collision counts by month'),
             ('C_HOUR', '03 hour', 'Hour', '2019 collision counts by hour'),
             ('C_WTHR', '04 weather', 'Weather code', 'Weather'),
             ('C_RSUR', '05 road surface', 'Road surface code', 'Road surface'),
             ('C_CONF', '06 collision configuration', 'Collision configuration code',
              'Collision configuration')]
    summaries = {}
    for field, name, xlabel, title in specs:
        table = df.groupby(field, dropna=False)['fatal'].agg(
            collisions='size', fatal_collisions='sum').sort_index().reset_index()
                                                                              
        numeric = pd.to_numeric(table[field], errors='coerce')
        table = (table.assign(_numeric=numeric)
                 .sort_values(['_numeric', field], na_position='last')
                 .drop(columns='_numeric').reset_index(drop=True))
        table['nonfatal_injury_collisions'] = table['collisions'] - table['fatal_collisions']
        table['fatal_share_percent'] = table['fatal_collisions'] / table['collisions'] * 100
        table['small_group_n_lt_100'] = table['collisions'].lt(100)
        assert int(table['collisions'].sum()) == n
        assert int(table['fatal_collisions'].sum()) == fatal
        table.to_csv(TABLES / f'{name}.csv', index=False, encoding='utf-8-sig')
        labels = table[field].fillna('<missing>').replace('', '<blank>').tolist()
        if field in ['C_MNTH', 'C_HOUR']:
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.bar(labels, table['collisions'], color='#3977A8')
            ax.set(xlabel=xlabel + ' (original code)', ylabel='Collisions', title=title)
            ax.tick_params(axis='x', labelrotation=45)
        else:
            fig, axes = plt.subplots(1, 2, figsize=(13, max(5, len(table)*.3)))
            for ax in axes:
                ax.set_yticks(range(len(labels)), labels)
                ax.invert_yaxis()
                ax.set_ylabel(xlabel)
            axes[0].barh(range(len(labels)), table['collisions'], color='#3977A8')
            axes[0].set(xlabel='Collisions', title=f'{title}: counts')
            colors = ['#AAAAAA' if small else '#D85B48'
                      for small in table['small_group_n_lt_100']]
            bars = axes[1].barh(range(len(labels)), table['fatal_share_percent'], color=colors)
            axes[1].bar_label(bars, labels=[f'n={v:,}' for v in table['collisions']],
                              padding=3, fontsize=8)
            axes[1].set(xlabel='Fatal collisions / all collisions in category',
                        title=f'{title}: fatal share')
            axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=100))
            axes[1].set_xlim(0, max(float(table['fatal_share_percent'].max())*1.6, 1))
        fig.text(.5, .012,
                 'Original category codes retained; consult dictionary. '
                 'Gray = n < 100. Shares describe recorded collisions, not travel risk.',
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .045, 1, 1))
        fig.savefig(FIGURES / f'{name}.png', bbox_inches='tight')
        plt.close(fig)
        summaries[field] = table.to_dict(orient='records')

    notes = f'''# Descriptive analysis

The unit is one recorded collision in 2019. Total: {n:,}; fatal: {fatal:,}; non-fatal injury: {n-fatal:,}; fatal share: {fatal/n:.2%}.

## Outputs

Severity, month and hour figures show collision counts. Weather, road-surface and configuration figures show counts and fatal shares, with category sample sizes. CSV tables include total, fatal and non-fatal injury counts. Categories with fewer than 100 collisions receive a visual small-sample flag, not a significance test.

## Interpretation

Original category codes are preserved pending official dictionary verification. The target maps C_SEV 1 to fatal and 2 to non-fatal injury, with secondary-reference support and official confirmation pending. Fatal shares use recorded collisions in each category as the denominator. No travel exposure or causal interpretation is available. These are unadjusted summaries; small groups may be unstable. Use Parquet to preserve data types when analysing results.
'''
    (TABLES / 'README.md').write_text(notes, encoding='utf-8')
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == checksum
    (TABLES / 'validation.json').write_text(json.dumps({
        'input_sha256': checksum, 'unique_collision_ids': True,
        'category_totals_match_overview': True, 'input_unchanged': True,
        'overview': overview}, indent=2), encoding='utf-8')
    print(json.dumps(overview, indent=2))
    print('Created 6 PNG figures, 6 CSV tables, README and validation record.')


if __name__ == '__main__':
    main()
