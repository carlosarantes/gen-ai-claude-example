from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MISSING = {"", "na", "n/a", "nan", "null", "none", "?", "-"}
ALL = "All numeric columns"
PREVIEW_ROWS = 50
HIGHLIGHT = "background-color: #fff3c4; font-weight: 600"


def impute(raw, missing, target):
    """Fill gaps in the target column (or every numeric column) with the column mean.

    Works on copies. Returns (output frame, mask of filled cells, report rows).
    """
    out = raw.copy()
    filled = pd.DataFrame(False, index=raw.index, columns=raw.columns)
    report = []
    columns = list(raw.columns) if target == ALL else [target]

    for col in columns:
        values = raw[col].where(~missing[col])
        nums = pd.to_numeric(values, errors="coerce")
        nums = nums.where(np.isfinite(nums))

        if (values.notna() & nums.isna()).any():
            report.append((col, "Skipped (non-numeric column)"))
        elif nums.notna().sum() == 0:
            report.append((col, "Skipped (no numeric values to average)"))
        elif not missing[col].any():
            report.append((col, "No missing values"))
        else:
            n = int(missing[col].sum())
            fill = f"{nums.mean():.6f}".rstrip("0").rstrip(".")
            out.loc[missing[col], col] = fill
            filled.loc[missing[col], col] = True
            report.append((col, f"Filled {n} value{'s' if n != 1 else ''} with mean {fill}"))
    return out, filled, report


st.set_page_config(page_title="CSV Mean Imputer")
st.title("CSV Mean Imputer")
st.caption("Fills missing values in a numeric column with the column mean.")

uploaded = st.file_uploader("Choose a CSV file", type="csv")
if uploaded is None:
    st.stop()

try:
    # Read everything as text so untouched cells are written back exactly as they were.
    raw = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
except Exception as exc:  # malformed or empty file
    st.error(f"Could not read that file: {exc}")
    st.stop()

if raw.empty:
    st.error("The file needs a header row and at least one data row.")
    st.stop()

missing = raw.apply(lambda s: s.str.strip().str.lower().isin(MISSING))
target = st.selectbox("Column to impute", [ALL, *raw.columns])
out, filled, report = impute(raw, missing, target)

total = int(filled.to_numpy().sum())
st.write(
    f"{len(out)} rows, {out.shape[1]} columns. "
    f"{total} missing value{'s' if total != 1 else ''} imputed."
)
st.table(pd.DataFrame(report, columns=["Column", "Result"]))

head = out.head(PREVIEW_ROWS)
styles = filled.loc[head.index].apply(lambda col: col.map(lambda f: HIGHLIGHT if f else ""))
st.dataframe(head.style.apply(lambda _: styles, axis=None))

st.download_button(
    "Download imputed CSV",
    out.to_csv(index=False).encode("utf-8"),
    file_name=f"imputed_{Path(uploaded.name).stem}.csv",
    mime="text/csv",
)