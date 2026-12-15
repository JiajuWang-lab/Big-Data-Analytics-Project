from pathlib import Path
import pandas as pd

                         
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "raw" / "2019 dataset en.csv"
OUTPUT = ROOT / "results" / "tables" / "audit"
OUTPUT.mkdir(parents=True, exist_ok=True)

                 
df = pd.read_csv(
    INPUT,
    dtype="string",
    keep_default_na=False,
    encoding="utf-8-sig",
)

required = ["C_CASE", "C_YEAR", "C_MNTH", "C_SEV"]
missing_columns = [c for c in required if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required fields: {missing_columns}")

                                
check = df.apply(lambda col: col.str.strip())

         
valid_case = check["C_CASE"].ne("")
summary = pd.DataFrame({
    "item": [
        "raw_rows",
        "columns",
        "unique_nonblank_cases",
        "blank_case_rows",
        "exact_duplicate_rows_after_first",
    ],
    "value": [
        len(df),
        len(df.columns),
        check.loc[valid_case, "C_CASE"].nunique(),
        (~valid_case).sum(),
        df.duplicated().sum(),
    ],
})
summary.to_csv(
    OUTPUT / "summary.csv", index=False, encoding="utf-8-sig"
)

                    
profile = pd.DataFrame({
    "column": df.columns,
    "blank_rows": [check[c].eq("").sum() for c in df.columns],
    "surrounding_space_rows": [
        df[c].ne(check[c]).sum() for c in df.columns
    ],
    "unique_values": [
        check[c].nunique() for c in df.columns
    ],
})
profile["blank_percent"] = (
    profile["blank_rows"] / len(df) * 100
).round(2)
profile.to_csv(
    OUTPUT / "column profile.csv",
    index=False,
    encoding="utf-8-sig",
)

                           
                       
frequency_tables = []
for column in df.columns:
    if column == "C_CASE":
        continue
    counts = check[column].value_counts(dropna=False)
    table = counts.rename_axis("value").reset_index(name="rows")
    table.insert(0, "column", column)
    frequency_tables.append(table)

pd.concat(frequency_tables, ignore_index=True).to_csv(
    OUTPUT / "field value counts.csv",
    index=False,
    encoding="utf-8-sig",
)

                
                        
for column in ["C_YEAR", "C_MNTH", "C_SEV"]:
    record_counts = (
        check.groupby(column).size().rename("raw_rows")
    )
    case_counts = (
        check.loc[valid_case]
        .groupby(column)["C_CASE"]
        .nunique()
        .rename("distinct_cases")
    )
    result = pd.concat(
        [record_counts, case_counts], axis=1
    ).fillna(0).reset_index()

    result.to_csv(
        OUTPUT / f"{column.replace(chr(95), chr(32))} counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

                     
                     
collision_columns = [
    c for c in check.columns
    if c.startswith("C_") and c != "C_CASE"
]

within_case_unique = (
    check.loc[valid_case]
    .groupby("C_CASE")[collision_columns]
    .nunique(dropna=False)
)

                        
conflicts = within_case_unique.gt(1)
conflict_summary = (
    conflicts.sum()
    .rename_axis("column")
    .reset_index(name="conflicting_cases")
)
conflict_summary.to_csv(
    OUTPUT / "collision consistency.csv",
    index=False,
    encoding="utf-8-sig",
)

conflicting_case_ids = conflicts.index[conflicts.any(axis=1)]
df.loc[check["C_CASE"].isin(conflicting_case_ids)].to_csv(
    OUTPUT / "conflicting collision rows.csv",
    index=False,
    encoding="utf-8-sig",
)

                   
rows_per_case = (
    check.loc[valid_case]
    .groupby("C_CASE")
    .size()
    .rename("rows")
)
rows_per_case.to_csv(
    OUTPUT / "rows per collision.csv",
    encoding="utf-8-sig",
)

              
print("\n=== Dataset summary ===")
print(summary.to_string(index=False))

for column in ["C_YEAR", "C_MNTH", "C_SEV"]:
    print(f"\n=== {column} Raw record frequencies ===")
    print(check[column].value_counts().sort_index().to_string())

print("\n=== Collision-field consistency ===")
print(conflict_summary.to_string(index=False))
print(f"\nConflicting collisions: {len(conflicting_case_ids):,}")
print(f"\nAudit results saved to: {OUTPUT}")
