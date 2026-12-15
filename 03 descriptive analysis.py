                                                                         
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

    notes = f'''# 第5步：描述性分析

分析单位：一起事故一行，年份为2019。共 {n:,} 起事故，其中致死事故 {fatal:,} 起，非致死伤人事故 {n-fatal:,} 起，致死占比 {fatal/n:.2%}。

## 文件说明

- 01 severity.png：严重程度分布。
- 02 month.png、03 hour.png：月份和小时的事故数，特殊代码单独保留。
- 04 weather.png、05 road surface.png、06 collision configuration.png：左侧显示事故数，右侧显示各类别致死占比，并标注该类别事故总数 n。
- 对应 CSV 中包含事故数、致死数、非致死伤人事故数和致死占比；小于100起的类别标记为小样本，图中显示为灰色。100只是展示提示阈值，不是统计显著性标准。

## 解释边界

- 类别编码保留原样，不猜测天气、路面或碰撞类型的文字含义，待官方数据字典核对后添加标签。
- fatal 标签沿用第4步映射：C_SEV=1 为致死，C_SEV=2 为非致死伤人；该映射已有二手资料支持，官方字典仍待补核。
- 致死占比 = 类别内致死事故数 / 类别内全部事故数。这里的“全部”指文件中记录的事故，不包括未纳入文件的事故。
- 没有交通流量、行驶里程或出行次数，因此不能解释为出行风险或因果效应。
- 未对其他因素进行调整；小样本类别的占比可能不稳定。本步骤不进行显著性检验，也不建立模型。
- CSV 中的前导零可能被 Excel 自动隐藏；正式分析继续使用 Parquet。

重新运行：`C:\\Users\\20753\\.venv\\Scripts\\python.exe src/03 descriptive analysis.py`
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
