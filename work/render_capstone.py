"""Render a public-safe paper only from a real run's aggregate metrics."""
import argparse
import html
import json
from pathlib import Path

REAL='FlyRank internship warehouse, daily GSC content performance'
NAMES={'prior_impressions':'Prior impressions baseline', 'random_forest':'Random forest'}
def render(r):
    if r.get('source') != REAL:
        raise ValueError('Refusing to write a public paper from synthetic or unverified results.')
    metric=r['metrics']
    if set(metric)!=set(NAMES) or r['winner_at_50'] not in NAMES:
        raise ValueError('Unexpected evaluation shape.')
    pct=lambda x:f'{float(x):.1%}'
    n=lambda x:f'{int(x):,}'
    m50=lambda k:pct(metric[k]['precision_at_50'])
    counts=r['row_counts']
    rows=''.join('<tr><th scope="row">'+html.escape(NAMES[key])+'</th>'+''.join(
            '<td>'+pct(metric[key][k])+'</td>' if k in metric[key] else '<td>Not available</td>'
            for k in ('precision_at_20','precision_at_50','precision_at_100','average_precision'))+'</tr>' for key in NAMES)
    bars=''.join(f'<div class="b"><span>{html.escape(NAMES[key])}</span><meter min="0" max="1" value="{float(metric[key]["precision_at_50"]):.6f}">{m50(key)}</meter><strong>{m50(key)}</strong></div>' for key in NAMES)
    abstract=(f'Can observable search signals help editors triage visible content ahead of an impressions decline? '
      'We fit a random forest on prior-month search metrics and compare it with a ranking by prior impressions. '
      'The test uses a later outcome window and clients excluded from training. '
      f'Precision at 50 was {m50("random_forest")} for the model and {m50("prior_impressions")} for the baseline, against {pct(r["holdout_prevalence"])} decline prevalence. '
      'The results inform review queues, not whether refreshing a page will improve traffic.')
    winner=NAMES[r['winner_at_50']]
    matches = {k: round(float(metric[k]["precision_at_50"]) * 50) for k in NAMES}
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prioritizing editorial review before search visibility declines</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f5f0;color:#18291f;font:17px/1.6 system-ui,sans-serif}}main{{margin:auto;width:min(880px,100%);padding:clamp(16px,4vw,52px)}}header,section{{margin:0 0 16px;padding:clamp(16px,3vw,28px);background:#fff;border:1px solid #cfdbd1;border-radius:14px}}h1{{font-size:clamp(2rem,5vw,3.45rem);letter-spacing:-.055em;line-height:1.03;margin:.3em 0}}h2{{line-height:1.2;margin:.35em 0}}.meta{{font-size:.8rem;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#286b54}}.table{{overflow-x:auto}}table{{width:100%;min-width:510px;border-collapse:collapse}}td,th{{padding:.43rem;text-align:left;border-bottom:1px solid #cfdbd1}}.b{{display:grid;grid-template-columns:11em 1fr 4em;gap:.5em;align-items:center;margin:.4em 0}}meter{{width:100%;height:1.4rem;accent-color:#286b54}}a{{color:#145742}}@media(max-width:540px){{.b{{grid-template-columns:1fr 3em}}.b span{{grid-column:1/-1}}}}
</style>
<main>
<header><p class="meta">FlyRank AI Internship · Machine Learning capstone</p><h1>Prioritizing editorial review before search visibility declines</h1><h2>Abstract</h2><p>{abstract}</p></header>
<section><h2>Introduction</h2><p>Editors have limited review slots. The decision is which already-visible pages to examine first, not which pages to rewrite automatically. A false positive costs editorial time; a missed decline can delay investigating the underlying issue.</p></section>
<section><h2>Data</h2><p>FlyRank’s gated pseudonymized warehouse (v20260703), daily content performance, March–June 2026. We aggregated Google Search Console observations by page and calendar month, required at least 100 prior impressions, and retained only complete daily measurements for both months in each pair. No raw rows, URLs, private queries or client identifiers are included.</p><p>Earlier pair: {n(counts['train_pair']['matched_complete_future'])} of {n(counts['train_pair']['eligible_at_decision'])} prior-eligible pages had complete subsequent coverage; later pair: {n(counts['test_pair']['matched_complete_future'])} of {n(counts['test_pair']['eligible_at_decision'])}. The client split retained {n(counts['train'])} training and {n(counts['holdout'])} test pages.</p></section>
<section><h2>Methodology</h2><p>Features: prior-month impressions, clicks, click-through rate, and impression-weighted average position when available. A decline means subsequent daily impressions were more than 20% below the prior daily average. Fit using March inputs and April outcomes, then evaluate May inputs against June outcomes. Training clients are disjoint from test clients. Missing-position imputation is fit on training only; IDs and future measures are excluded from features. Both rankings use the same test set. Precision@K is the fraction of the top K pages that subsequently met the decline definition.</p></section>
<section><h2>Results</h2><p>At 50 review slots, the random forest identified {matches["random_forest"]} subsequent declines versus {matches["prior_impressions"]} for the visibility baseline at the same review budget.</p><p>Held-out prevalence: {pct(r['holdout_prevalence'])}; test clients: {n(counts['holdout_clients'])}.</p>{bars}<div class="table"><table><thead><tr><th>Ranking</th><th>P@20</th><th>P@50</th><th>P@100</th><th>Avg. precision</th></tr></thead><tbody>{rows}</tbody></table></div><p>Among the first 50 using the stronger P@50 ranking (ties favor the baseline), {n(r['reviewed_50']['matches'])} met the decline definition and {n(r['reviewed_50']['nonmatches'])} did not.</p></section>
<section><h2>Limitations</h2><p>Evaluation covers a single later month pair and selected pages with complete future coverage; missing future observations are excluded, not treated as zero. Zero impressions in recorded data can still have measurement caveats. Generalization to other clients and seasons is not established. Precision is not evidence that any refresh causes a visibility gain or explains Google’s algorithm.</p></section>
<section><h2>Ranked recommendations</h2><ol><li><strong>Review the top 20 first.</strong> Start with {winner.lower()} on this evaluation; verify search visibility and check indexability, content quality and reporting gaps before acting.</li><li><strong>Expand to 50 only with capacity.</strong> Use the measured hit rate and required editorial effort to decide whether the extra review slots are worthwhile.</li><li><strong>Monitor and re-evaluate.</strong> Track reviewed outcomes and compare both methods on another untouched month pair before scaling; never automate rewrites based on this score.</li></ol></section>
<section><h2>Reproducibility</h2><p><a href="https://github.com/Bitshank-2338/flyrank-ai-starter-notebook">Repository</a> · <a href="https://github.com/Bitshank-2338/flyrank-ai-starter-notebook/blob/main/work/notebooks/capstone.ipynb">Capstone notebook</a>. Download the approved March–June partitions or use a read token in your runtime. The repository records pooled result metrics and instructions.</p></section>
<section><h2>Acknowledgments and data credit</h2><p><a href="https://flyrank.ai">Built on the FlyRank ML Internship dataset</a>.</p></section>
</main></html>"""

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics', type=Path)
    p.add_argument('--output',type=Path,default=Path('paper/index.html'))
    a=p.parse_args()
    page=render(json.loads(a.metrics.read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(page)
