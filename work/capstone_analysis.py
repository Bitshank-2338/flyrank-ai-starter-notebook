"""Content-review ranking. Read approved data privately; emit only pooled metrics."""
import argparse
import calendar
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

MONTHS = ('2026-03-01', '2026-04-01', '2026-05-01', '2026-06-01')
ROOT = 'hf://datasets/FlyRank/internship-warehouse@main/fact_content_daily_performance'
KEYS = ['client_hash_id', 'content_hash_id']
FEATURES = ['past_impressions', 'past_clicks', 'past_ctr', 'past_position']
SEED = 42

def aggregate(con, scan):
    """Projects only columns used; counts dates so duplicates cannot mimic coverage."""
    return con.execute(f"""
    SELECT client_hash_id, content_hash_id, date_trunc('month', report_date) AS month,
           COUNT(*) AS n_rows, COUNT(DISTINCT CAST(report_date AS DATE)) AS n_days,
           COUNT(gsc_impressions) AS n_measured,
           SUM(gsc_impressions) AS impressions, SUM(gsc_clicks) AS clicks,
           SUM(gsc_impressions * gsc_avg_position)
            FILTER (WHERE gsc_impressions > 0 AND gsc_avg_position > 0)
            / NULLIF(SUM(gsc_impressions)
              FILTER (WHERE gsc_impressions > 0 AND gsc_avg_position > 0), 0) AS position
    FROM {scan}
    WHERE report_date >= DATE '2026-03-01' AND report_date < DATE '2026-07-01'
      AND client_hash_id IS NOT NULL AND content_hash_id IS NOT NULL
    GROUP BY 1,2,3
    """).df()

def warehouse():
    import duckdb
    token = os.environ.get('HF_TOKEN')
    if not token:
        raise SystemExit('Set HF_TOKEN locally after accepting dataset access. Never put it in a notebook or Git.')
    return read_partitions([f"{ROOT}/month={month[:7]}/*.parquet" for month in MONTHS], token=token)

def read_partitions(paths, token=None):
    """Aggregate one month at a time to bound memory. Requires March to June in order."""
    import duckdb
    if len(paths) != 4:
        raise ValueError("Provide the four March–June partitions in order.")
    frames = []
    for month, path in zip(MONTHS, paths):
        with duckdb.connect(config={"memory_limit":"2GB","threads":"1","preserve_insertion_order":"false"}) as con:
            if token:
                con.execute("CREATE SECRET flyrank_hf (TYPE huggingface, TOKEN ?)", [token])
            safe_path = str(path).replace(chr(39), chr(39)*2)
            df = aggregate(con, f"read_parquet('{safe_path}', hive_partitioning=false)")
            if df.empty or not pd.to_datetime(df.month).eq(pd.Timestamp(month)).all():
                raise ValueError(f"The partition supplied for {month} is empty or has the wrong dates.")
            frames.append(df)
    return pd.concat(frames, ignore_index=True)

def pair(monthly, past, future):
    days = lambda m: calendar.monthrange(int(m[:4]), int(m[5:7]))[1]
    def select(month, columns):
        frame = monthly.loc[monthly.month.eq(pd.Timestamp(month))]
        valid = frame.n_days.eq(days(month)) & frame.n_rows.eq(frame.n_days) & frame.n_measured.eq(frame.n_days)
        return frame.loc[valid, KEYS + columns]
    p = select(past, ['impressions','clicks','position']).rename(columns=lambda c: c if c in KEYS else 'past_'+c)
    p = p.loc[p.past_impressions.ge(100)].copy()
    f = select(future, ['impressions']).rename(columns={'impressions': 'future_impressions'})
    x = p.merge(f, on=KEYS, how='inner', validate='one_to_one')
    x['past_ctr'] = x.past_clicks / x.past_impressions
    x['label'] = (x.future_impressions / days(future) < .8 * x.past_impressions / days(past)).astype(int)
    return x, {'eligible_at_decision':len(p), 'matched_complete_future':len(x)}

def precision(scores, labels, k):
    idx=np.argsort(-np.asarray(scores), kind='stable')[:k]
    return float(np.asarray(labels)[idx].mean())

def evaluate(monthly, source):
    monthly=monthly.copy()
    monthly['month']=pd.to_datetime(monthly.month)
    assert set(monthly.month.unique()) == set(pd.to_datetime(MONTHS)), 'Missing or unexpected source month.'
    assert not monthly.duplicated(KEYS+['month']).any(), 'Monthly grain is not unique.'
    first, first_counts=pair(monthly,*MONTHS[:2])
    later, later_counts=pair(monthly,*MONTHS[2:])
    # Define candidate groups from March only, never with June outcomes. Assign all remaining
    # clients including any clients first seen in May to the later holdout.
    clients=np.array(sorted(monthly.loc[monthly.month.eq(pd.Timestamp(MONTHS[0])),KEYS[0]].unique()))
    train_ix,_=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED).split(clients,groups=clients))
    train=first[first[KEYS[0]].isin(clients[train_ix])].sort_values(KEYS)
    test=later[~later[KEYS[0]].isin(clients[train_ix])].sort_values(KEYS)
    assert set(train[KEYS[0]]).isdisjoint(test[KEYS[0]]), 'Client leakage.'
    assert set(FEATURES).isdisjoint(KEYS+['label','future_impressions']), 'Feature leakage.'
    if len(test)<50 or min(train.label.nunique(), test.label.nunique())!=2:
        raise ValueError('Not enough complete, labelled held-out pages for the predeclared evaluation.')
    model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RandomForestClassifier(
        n_estimators=150,min_samples_leaf=20,random_state=SEED,n_jobs=2))
    model.fit(train[FEATURES],train.label)
    options={'prior_impressions':test.past_impressions.to_numpy(),
             'random_forest':model.predict_proba(test[FEATURES])[:,1]}
    metrics={}
    for name,scores in options.items():
        metrics[name]={f'precision_at_{k}':precision(scores,test.label,k) for k in (20,50,100) if len(test)>=k}
        metrics[name]['average_precision']=float(average_precision_score(test.label,scores))
    winner=max(metrics,key=lambda name:metrics[name]['precision_at_50'])
    top=np.argsort(-options[winner],kind='stable')[:50]
    fp=test.iloc[top].label.eq(0)
    without_fp=int((~fp).sum())
    return dict(source=source, windows=list(MONTHS), seed=SEED, row_counts={
        'train_pair':first_counts,'test_pair':later_counts,'train':len(train),'holdout':len(test),
        'train_clients':train[KEYS[0]].nunique(),'holdout_clients':test[KEYS[0]].nunique()},
        holdout_prevalence=float(test.label.mean()), metrics=metrics,winner_at_50=winner,
        reviewed_50=dict(matches=without_fp,nonmatches=50-without_fp),
        note='Complete future measurement is needed for labels; this evidence applies to observed eligible pages only.')

def synthetic():
    rng=np.random.default_rng(SEED)
    rows=[]
    for c in range(20):
        for i in range(60):
            past=int(rng.integers(100,2500))
            for j,m in enumerate(MONTHS):
                days=calendar.monthrange(int(m[:4]),int(m[5:7]))[1]
                imp=past if j%2==0 else int(past*(.55 if (c+i+j)%3==0 else .95))
                rows.append((f'synthetic-{c}',f'page-{i}',m,days,days,days,imp,imp//40,10+i%15))
    return pd.DataFrame(rows,columns=KEYS+['month','n_rows','n_days','n_measured','impressions','clicks','position'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true',help='Use invented data to test the pipeline, not substantiate claims.')
    p.add_argument('--out',type=Path)
    p.add_argument('--local-parquet', nargs=4, metavar='FILE',help='Authorized March to June daily Parquet files. Do not commit them.')
    args=p.parse_args()
    if args.smoke and args.local_parquet:
        p.error("--smoke and --local-parquet cannot be combined")
    data = synthetic() if args.smoke else (read_partitions(args.local_parquet) if args.local_parquet else warehouse())
    result=evaluate(data,
                    'synthetic pipeline check only' if args.smoke else 'FlyRank internship warehouse, daily GSC content performance')
    body=json.dumps(result,indent=2)+'\n'
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(body)
    print(body,end='')

if __name__=='__main__':
    main()
