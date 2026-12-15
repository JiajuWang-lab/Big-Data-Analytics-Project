# Big-Data-Analytics-Project

This project examines fatal versus non-fatal injury collisions in the supplied 2019 National Collision Database (NCDB) file. A separate experiment compares equivalent CSV processing tasks in Pandas, DuckDB and local PySpark.

## Main outputs

- `report/Canadian Collision Final Report.docx`: English technical report.
- `report/Canadian Collision Final Report.pdf`: PDF copy of the report.
- `report/Canadian Collision Final Presentation.pptx`: ten-slide presentation with editable charts, Chinese presenter notes and evidence references.
- `report/Canadian Collision Final Report CN.docx` and its PDF copy: Chinese report.
- `report/Canadian Collision Submission Package.zip`: selected code, saved models, processed data and results. It excludes the raw CSV and large replicated workloads.

## Results

The original 272,301 records were consolidated into 105,782 distinct collisions, including 1,623 fatal collisions under the current label mapping. The fixed test set contains 21,157 collisions, including 325 fatal cases.

| Model | Test average precision | Fatal-class precision | Fatal-class recall |
| --- | ---: | ---: | ---: |
| Dummy | 0.0154 | 0.00% | 0.00% |
| Logistic regression | 0.0664 | 0.00% | 0.00% |
| Random forest | 0.0714 | 3.97% | 58.15% |

Classification metrics use the threshold fixed at 0.5. Average precision (AP) measures ranking quality and is not accuracy. Logistic regression made no positive predictions at this threshold. Random forest identified 189 of 325 fatal cases and produced 4,573 false positives. The paired bootstrap interval for its AP improvement over logistic regression includes zero.

The processing benchmark covered 1x, 5x, 10x and 20x workloads, with one warm-up and five measured repetitions per framework and size. All 72 runs produced matching grouped results. DuckDB had the lowest median processing time at every tested size on this computer.

## Project structure

| Directory | Contents |
| --- | --- |
| `data/raw` | Unmodified source CSV, renamed to `2019 dataset en.csv` |
| `data/processed` | Collision-level table and fixed train/test split |
| `data/benchmark` | Replicated CSVs used only for performance experiments |
| `src` | Data audit, preparation, modelling, evaluation and benchmark scripts |
| `results/tables` | Audits, descriptive tables, validation and test metrics |
| `results/figures` | Descriptive and model-evaluation figures |
| `results/models` | Saved preprocessing/model pipelines and training metadata |
| `results/benchmarks` | Timing, throughput, memory, environment records and charts |
| `report` | Reports, presentation and submission package |

## Environment

The analytical runs used Python 3.14.3, scikit-learn 1.10.0, Pandas 3.1.2, DuckDB 2.0.1, PySpark 4.3.0 and Java 17.0.21.1. Installed Python dependencies are recorded in `requirements.txt`. Java is installed separately.

The existing analysis environment is at `C:\Users\20753\.venv`. The generated reports and presentation are included as outputs. Report-generation scripts are excluded from the source-code deliverables.

## Running the available analysis

Use a project copy when reproducing experiments, since several scripts overwrite their outputs. Paths containing spaces must be quoted.

```powershell
cd "C:\Users\20753\Documents\CanadianCollisionProject"
& "C:\Users\20753\.venv\Scripts\python.exe" ".\src\audit.py"
& "C:\Users\20753\.venv\Scripts\python.exe" ".\src\build collisions.py"
& "C:\Users\20753\.venv\Scripts\python.exe" ".\src\descriptive analysis.py"
& "C:\Users\20753\.venv\Scripts\python.exe" ".\src\freeze split.py"
```

These steps audit the raw records, build one row per collision, produce descriptive results and verify the frozen split. They do not train models.

`src/train models.py` trains Dummy, logistic regression and random forest using the fixed training split and five-fold parameter selection. The script was reconstructed from the recorded implementation after its source file was found missing. Its settings and fold membership were checked against saved training records; it has not been rerun since reconstruction. Running it replaces saved models and training tables, so use a project copy.

```powershell
& "C:\Users\20753\.venv\Scripts\python.exe" ".\src\train models.py"
```

`src/evaluate models.py` evaluates the saved models without fitting them. It refuses to overwrite an existing evaluation manifest. Preserve that protection and do not repeatedly tune decisions against the test results.

`src/benchmark.py` generates replicated workloads and repeats the performance measurements. It requires additional disk space, available RAM and several minutes. Its temporary-path settings apply only to its processes. Existing benchmark outputs can be inspected without rerunning it.

## Methods and interpretation

- The analytical unit is a collision, identified by `C_CASE`. Repeated person/vehicle records are not independent collisions.
- The train/test split is stratified by the fatal label, uses 80%/20% allocation and fixes the random seed at 42.
- Parameter selection used five-fold validation within training data, with one-hot encoding fitted inside each fold.
- Collision identifiers, the severity field supplying the target, constant year and person injury outcomes are excluded from predictors.
- Replicated benchmark records never enter model training or substantive safety conclusions.

## Limitations and outstanding checks

Official dictionary confirmation, source completeness and redistribution terms still require verification. The current fatal-label mapping has secondary-reference support; original category codes remain visible pending official interpretation.

Full-data descriptive exploration preceded the split-based model evaluation, so the test data were not entirely unseen during exploration. Threshold optimization, probability calibration, alternative unknown-code sensitivity analysis and adjusted coefficient interpretation were not completed.

Results concern one year of recorded collisions, without geographic detail or traffic-exposure denominators. They do not establish causation, travel risk or future-year performance. The framework comparison uses local Spark, replicated data and uncontrolled operating-system file caches; it does not demonstrate multi-node scaling.
