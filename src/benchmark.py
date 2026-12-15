                                                                                       
from pathlib import Path
import argparse
import ctypes
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/benchmarks'
DATA = ROOT / 'data/benchmark'
FIELDS = ['replica_id', 'C_CASE', 'C_YEAR', 'C_MNTH', 'C_WDAY', 'C_HOUR',
          'C_SEV', 'C_VEHS', 'C_CONF', 'C_RCFG', 'C_WTHR', 'C_RSUR', 'C_RALN', 'C_TRAF']
GROUPS = ['C_WTHR', 'C_RSUR', 'C_SEV']


def short_path(path):
    buf = ctypes.create_unicode_buffer(4096)
    if not ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 4096):
        raise OSError(f'Cannot resolve short path: {path}')
    return buf.value


def worker(engine, factor, output):
    import pandas as pd
    path = DATA / f'workload {factor}x.csv'
    if engine == 'pandas':
        def task():
            frame = pd.read_csv(path, dtype='string', keep_default_na=False,
                                usecols=FIELDS)
            frame = frame.apply(lambda col: col.str.strip())
            result = (frame.drop_duplicates(['replica_id', 'C_CASE'])
                      .groupby(GROUPS).size().rename('collisions').reset_index())
            return result
        close = lambda: None
    elif engine == 'duckdb':
        import duckdb
        connection = duckdb.connect()
        connection.execute("SET threads=2")
        connection.execute("SET memory_limit='768MB'")
        projection = ','.join(f'trim("{c}") AS "{c}"' for c in FIELDS)
        escaped = str(path).replace("'", "''")
        query = f'''WITH cleaned AS (
            SELECT {projection} FROM read_csv('{escaped}', header=true, all_varchar=true,
            nullstr='__BENCHMARK_NEVER_NULL__')),
            collisions AS (SELECT DISTINCT * FROM cleaned)
            SELECT C_WTHR,C_RSUR,C_SEV,count(*) AS collisions FROM collisions
            GROUP BY C_WTHR,C_RSUR,C_SEV'''
        def task():
            return connection.execute(query).fetchdf()
        close = connection.close
    else:
        from pyspark.sql import SparkSession, functions as F, types as T
        all_cols = path.open(encoding='utf-8').readline().strip().split(',')
        schema = T.StructType([T.StructField(c, T.StringType(), True) for c in all_cols])
        spark = (SparkSession.builder.master('local[2]').appName('NCDB benchmark')
                 .config('spark.driver.memory', '512m')
                 .config('spark.sql.shuffle.partitions', '4')
                 .config('spark.ui.enabled', 'false')
                 .config('spark.sql.adaptive.enabled', 'false')
                 .getOrCreate())
        spark.sparkContext.setLogLevel('ERROR')
        def task():
            frame = spark.read.option('header', True).schema(schema).csv(str(path))
            frame = frame.select([F.trim(F.col(c)).alias(c) for c in FIELDS])
            result = (frame.dropDuplicates(['replica_id', 'C_CASE'])
                      .groupBy(*GROUPS).count().collect())
            return pd.DataFrame([list(r) for r in result], columns=GROUPS+['collisions'])
        close = spark.stop

    def normalized(frame):
        frame = frame[GROUPS + ['collisions']].copy()
        for c in GROUPS:
            frame[c] = frame[c].astype(str)
        frame['collisions'] = frame['collisions'].astype('int64')
        return frame.sort_values(GROUPS).reset_index(drop=True)

                                                                               
    first = normalized(task())
    first_finished = time.perf_counter()
    gc.collect()
    start = time.perf_counter()
    second = normalized(task())
    elapsed = time.perf_counter() - start
    pd.testing.assert_frame_equal(first, second)
    expected = pd.read_csv(OUT / 'expected groups.csv', dtype={c: str for c in GROUPS})
    expected['collisions'] *= factor
    pd.testing.assert_frame_equal(second, normalized(expected))
    Path(output).write_text(json.dumps({'steady_seconds': elapsed,
        'first_finished_clock': first_finished, 'correct': True,
        'collision_count': int(second['collisions'].sum()),
        'groups': len(second)}), encoding='utf-8')
    close()


def orchestrate():
    import psutil
    import pandas as pd
    import importlib.metadata
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    temp = OUT / 'tmp'
    temp.mkdir(exist_ok=True)
    source = ROOT / 'data/raw/2019 dataset en.csv'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = pd.read_csv(source, dtype='string', keep_default_na=False)
    checked = raw[[c for c in FIELDS if c != 'replica_id']].apply(lambda c: c.str.strip())
    assert checked.C_CASE.ne('').all() and checked.C_YEAR.nunique() == 1
    assert not checked.groupby('C_CASE').nunique().gt(1).any().any()
    expected = (checked.drop_duplicates('C_CASE').groupby(GROUPS).size()
                .rename('collisions').reset_index().sort_values(GROUPS))
    expected.to_csv(OUT / 'expected groups.csv', index=False)
    n = len(raw)
    del raw, checked
    gc.collect()
    env = os.environ.copy()
    env.update({'TEMP': short_path(temp), 'TMP': short_path(temp),
                'SPARK_LOCAL_IP': '127.0.0.1', 'OMP_NUM_THREADS': '2',
                'OPENBLAS_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
                'NUMEXPR_NUM_THREADS': '2'})
    if not env.get('JAVA_HOME'):
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
            r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment') as key:
            env['JAVA_HOME'] = winreg.QueryValueEx(key, 'JAVA_HOME')[0]
    env['PATH'] = str(Path(env['JAVA_HOME']) / 'bin') + ';' + env['PATH']
    environment = {'platform': platform.platform(), 'processor': platform.processor(),
        'python': platform.python_version(), 'logical_cpus': psutil.cpu_count(),
        'physical_cpus': psutil.cpu_count(logical=False),
        'total_ram_bytes': psutil.virtual_memory().total,
        'available_ram_at_start': psutil.virtual_memory().available,
        'versions': {p: importlib.metadata.version(p) for p in ['pandas','duckdb','pyspark','psutil']},
        'java': subprocess.run([str(Path(env['JAVA_HOME'])/'bin/java.exe'), '-version'],
                              capture_output=True, text=True).stderr,
        'source_sha256': source_hash, 'threads': 2,
        'memory_policy': 'Skip size if available RAM < max(1.1 GiB, rows*350 bytes + 512 MiB); kill worker if process tree RSS exceeds 80% of pre-run available RAM or system available < 300 MiB.',
        'timing_policy': 'End-to-end = process launch through first materialized sorted result (includes Python imports and engine startup; excludes teardown). Steady = second identical read/clean/dedup/group/materialize/sort, engine ready. No application persistence. OS file cache uncontrolled/warm.',
        'memory_policy_detail': '50 ms sampled sum of RSS for worker and descendants, including Spark JVM; shared pages may be counted more than once. Peak covers startup and both tasks, not isolated steady task.',
        'warmup': 'One unmeasured fresh worker per framework-size condition; five measured fresh workers. Each worker executes first task then steady task.',
        'order_seed': 42}
    (OUT / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    records = []
    rng = random.Random(42)
    for factor in [1, 5, 10, 20]:
        required = max(1.1*1024**3, n*factor*350 + 512*1024**2)
        if psutil.virtual_memory().available < required:
            records.append({'factor': factor, 'engine': 'all', 'status': 'skipped_memory',
                            'available_bytes': psutil.virtual_memory().available,
                            'required_available_bytes': int(required)})
            pd.DataFrame(records).to_csv(OUT / 'benchmark runs.csv', index=False)
            print(f'SKIP {factor}x: available memory below guard', flush=True)
            continue
        path = DATA / f'workload {factor}x.csv'
        with source.open('rb') as src:
            header = src.readline()
            body = src.read().splitlines(keepends=True)
        with path.open('wb') as target:
            target.write(b'replica_id,' + header)
            for replica in range(factor):
                prefix = str(replica).encode() + b','
                target.writelines(prefix + line for line in body)
        del body
        gc.collect()
        engines = ['pandas', 'duckdb', 'pyspark']
        for iteration in range(6):
            order = engines.copy()
            rng.shuffle(order)
            for engine in order:
                tag = f'{factor}x {engine} {iteration}'
                result_path = OUT / f'{tag}.json'
                log_path = OUT / f'{tag}.log'
                available = psutil.virtual_memory().available
                cap = max(700*1024**2, available*.8)
                start = time.perf_counter()
                peak, status = 0, 'ok'
                with log_path.open('w', encoding='utf-8') as log:
                    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                        '--worker', engine, '--factor', str(factor), '--output', str(result_path)],
                        stdout=log, stderr=log, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
                    while proc.poll() is None:
                        try:
                            parent = psutil.Process(proc.pid)
                            tree = [parent] + parent.children(recursive=True)
                            rss = sum(p.memory_info().rss for p in tree if p.is_running())
                            peak = max(peak, rss)
                            if rss > cap or psutil.virtual_memory().available < 300*1024**2:
                                status = 'stopped_memory'
                            elif time.perf_counter()-start > 180:
                                status = 'timeout'
                            if status != 'ok':
                                for p in reversed(tree):
                                    try: p.kill()
                                    except psutil.Error: pass
                                break
                        except psutil.Error:
                            pass
                        time.sleep(.05)
                    proc.wait()
                row = {'factor': factor, 'engine': engine, 'iteration': iteration,
                       'warmup': iteration == 0, 'input_rows': n*factor,
                       'input_bytes': path.stat().st_size, 'peak_tree_rss_bytes': peak,
                       'status': status, 'exit_code': proc.returncode}
                if status == 'ok' and proc.returncode == 0 and result_path.exists():
                    result = json.loads(result_path.read_text())
                    row.update(result)
                    row['end_to_end_seconds'] = result['first_finished_clock'] - start
                    row['steady_rows_per_second'] = n*factor/result['steady_seconds']
                elif status == 'ok':
                    row['status'] = 'failed'
                records.append(row)
                pd.DataFrame(records).to_csv(OUT / 'benchmark runs.csv', index=False)
                print(f'{tag}: {row["status"]} peak={peak/1024**2:.0f} MiB', flush=True)
            if iteration == 0:
                                                                              
                engines = [e for e in engines if any(r.get('engine') == e and r.get('factor') == factor
                           and r.get('status') == 'ok' for r in records)]
        print(f'Completed {factor}x', flush=True)
    runs = pd.DataFrame(records)
    good = runs.loc[runs.status.eq('ok') & runs.warmup.eq(False)].copy()
    summaries = []
    for (factor, engine), part in good.groupby(['factor','engine']):
        row = {'factor': factor, 'engine': engine, 'repeats': len(part)}
        for metric in ['steady_seconds','end_to_end_seconds','steady_rows_per_second','peak_tree_rss_bytes']:
            row[f'{metric}_median'] = float(part[metric].median())
            row[f'{metric}_q25'] = float(part[metric].quantile(.25))
            row[f'{metric}_q75'] = float(part[metric].quantile(.75))
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / 'benchmark summary.csv', index=False)
    runs[[c for c in ['factor','engine','iteration','warmup','status','correct','collision_count','groups']
          if c in runs]].to_csv(OUT / 'correctness checks.csv', index=False)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = OUT / 'figures'
    figures.mkdir(exist_ok=True)
    for metric, label, scale in [('steady_seconds','Engine-ready time (seconds)',1),
        ('end_to_end_seconds','End-to-end time (seconds)',1),
        ('steady_rows_per_second','Throughput (input rows/second)',1),
        ('peak_tree_rss_bytes','Sampled process-tree peak RSS (MiB)',1/1024**2)]:
        fig, ax = plt.subplots(figsize=(8,5))
        for engine, part in summary.groupby('engine'):
            part = part.sort_values('factor')
            med = part[f'{metric}_median']*scale
            ax.errorbar(part.factor, med, yerr=[med-part[f'{metric}_q25']*scale,
                part[f'{metric}_q75']*scale-med], marker='o', capsize=4, label=engine)
        ax.set(xlabel='Replicated workload multiplier', ylabel=label,
               title='NCDB local processing benchmark (median and IQR)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / f'{metric.replace(chr(95), chr(32))}.png', dpi=150)
        plt.close(fig)
    (OUT / 'README.md').write_text(
        '# Local processing benchmark\n\nSee environment.json for timing, thread, memory and cache policies. All engines use string schemas, trim the same collision fields, deduplicate validated replica/collision keys and aggregate weather, surface and severity. Source consistency makes DuckDB DISTINCT equivalent to key-based deduplication. Every successful output is compared against a common reference.\n\nEach engine-size condition has one unmeasured warm-up and five measured fresh workers. Each worker measures first-task time including startup, followed by an engine-ready second read and task. Framework order is randomized within increasing workload sizes. OS file caches are not cleared. Shutdown is excluded. Process-tree RSS includes startup and both tasks, including the Spark JVM. Shared pages may be double-counted and 50 ms sampling may miss brief peaks.\n\nReplicas are used only for performance. Memory guards may skip or stop workloads; benchmark runs.csv records actual outcomes. Thread settings are budgets rather than OS-level isolation. Background system load is uncontrolled. Spark runs in local[2] mode. The original CSV is unchanged and synthetic inputs are in data/benchmark.\n', encoding='utf-8')
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker')
    parser.add_argument('--factor', type=int)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.factor, args.output)
    else:
        orchestrate()
