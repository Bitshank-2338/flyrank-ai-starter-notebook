# FlyRank capstone reproduction

This capstone extends the submitted content-refresh prioritization lane. It compares a random forest with a prior-impressions ranking on exactly the same independent test set.

## Source and environment

- Source: FlyRank internship warehouse release v20260703, March–June 2026 daily content performance. Obtain access through [the official dataset page](https://huggingface.co/datasets/FlyRank/internship-warehouse). The gated files must never be committed or redistributed.
- Verified environment: Python 3.12, DuckDB 1.5.6, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0.
- The real run was independently rerun by executing all notebook code cells, and the aggregate JSON matched exactly. The simultaneous multi-month query initially exceeded the 2 GB memory setting; the final runner processes one month at a time.
- The study reports aggregate counts and scores only. Use cases are editorial triage, not automated content updates or causal claims.

## Run from the repository root

```sh
python -m pip install duckdb==1.5.6 pandas==2.2.3 numpy==2.3.5 scikit-learn==1.8.0
python work/capstone_analysis.py --smoke
python work/capstone_analysis.py --local-parquet MARCH_FILE APRIL_FILE MAY_FILE JUNE_FILE --out rerun-metrics.json
python work/render_capstone.py rerun-metrics.json --output paper/index.html
```

Alternatively set `HF_TOKEN` in a private runtime environment and omit `--local-parquet`. Do not write credentials in notebooks, Git, or messages. See [capstone notebook](notebooks/capstone.ipynb), [real aggregate metrics](capstone-metrics.json), and the [published paper URL](../submission/paper_url.txt).
