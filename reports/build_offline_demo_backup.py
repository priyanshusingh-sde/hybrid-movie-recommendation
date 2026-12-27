"""Build a self-contained offline HTML demo backup using REAL serving bundle outputs (zero CDN/TMDb)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recsys.serve import OnlineRecommender, RecommendationFilters, load_serving_bundle


def _persona_recs(rec: OnlineRecommender, label: str, ratings: dict[int, float], genres: list[str] | None = None) -> dict:
    std = rec.recommend(ratings, filters=RecommendationFilters(genres=genres), n=6)
    mmr = rec.recommend(ratings, filters=RecommendationFilters(genres=genres, diversity_lambda=0.75), n=6)
    return {
        "label": label,
        "ratings_count": len(ratings),
        "fallback_used": len(ratings) == 0,
        "latency_ms": round(rec.last_latency_ms_, 1),
        "standard": [it.to_dict() for it in std],
        "mmr": [it.to_dict() for it in mmr],
    }


def main() -> None:
    bundle = load_serving_bundle(ROOT / "artifacts" / "serve" / "ml-20m_v1.0.0", require_no_demographics=True)
    rec = OnlineRecommender(bundle)

    scifi = bundle.movies.loc[bundle.movies["genres"].str.contains("Sci-Fi", na=False)].sort_values("train_pop", ascending=False).head(10)["movie_id"].tolist()
    drama = bundle.movies.loc[bundle.movies["genres"].str.contains("Drama", na=False)].sort_values("train_pop", ascending=False).head(10)["movie_id"].tolist()

    personas = {
        "scifi": _persona_recs(rec, "Sci-Fi Fan (5 ratings)", {int(scifi[0]): 5.0, int(scifi[1]): 5.0, int(scifi[2]): 4.5, int(scifi[4]): 4.0, int(scifi[7]): 2.0}),
        "drama": _persona_recs(rec, "Classic Drama Fan (5 ratings)", {int(drama[0]): 5.0, int(drama[1]): 5.0, int(drama[2]): 4.5, int(drama[3]): 4.0, int(drama[8]): 2.5}),
        "newbie": _persona_recs(rec, "Brand-New User (0 ratings, Sci-Fi fallback)", {}, genres=["Sci-Fi"]),
    }

    cap = json.loads((ROOT / "reports" / "capstone_analysis_summary.json").read_text(encoding="utf-8"))
    top_stats = cap.get("pairwise_stats", [])[:6]
    data_json = json.dumps({"personas": personas, "stats": top_stats, "bundle_version": bundle.bundle_version, "n_items": bundle.n_items})

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>CineHybrid — Offline Demo Backup (Real ML-20M Bundle Outputs)</title>
<style>
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:#090d16; color:#f1f5f9; padding:24px; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:26px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:20px; }}
  button {{ background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:10px; padding:8px 14px; font-size:13px; cursor:pointer; }}
  button.active {{ background:#4f46e5; border-color:#6366f1; color:#fff; font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:14px; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:14px; padding:14px; }}
  .badge {{ display:inline-block; background:#312e81; color:#c7d2fe; padding:2px 8px; border-radius:99px; font-size:11px; font-weight:600; }}
  .title {{ font-weight:700; font-size:15px; margin:8px 0 4px; }}
  .meta {{ color:#94a3b8; font-size:12px; margin-bottom:8px; }}
  ul {{ margin:8px 0 0; padding-left:18px; font-size:12px; color:#cbd5e1; }}
  li {{ margin-bottom:4px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:24px; background:#111827; border-radius:12px; overflow:hidden; font-size:12px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid #1f2937; text-align:left; }}
  th {{ background:#0f172a; color:#94a3b8; text-transform:uppercase; font-size:11px; }}
  .foot {{ margin-top:24px; font-size:11px; color:#64748b; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>CineHybrid — Offline Demo Backup</h1>
  <p class="sub">100% self-contained snapshot generated directly from real <code>artifacts/serve/ml-20m_v{html.escape(bundle.bundle_version)}/</code> ({bundle.n_items:,} movies). Zero external network calls or TMDb assets.</p>
  <div class="bar">
    <button id="p-scifi" class="active" onclick="setPersona('scifi')">Sci-Fi Fan (5 ratings)</button>
    <button id="p-drama" onclick="setPersona('drama')">Classic Drama Fan (5 ratings)</button>
    <button id="p-newbie" onclick="setPersona('newbie')">New User (0 ratings fallback)</button>
    <span style="margin-left:auto;"></span>
    <button id="m-std" class="active" onclick="setMode('standard')">Standard LambdaRank</button>
    <button id="m-mmr" onclick="setMode('mmr')">Diverse MMR (λ=0.75)</button>
  </div>
  <div id="info" class="sub"></div>
  <div id="cards" class="grid"></div>
  <h2 style="margin-top:28px;font-size:18px;">Verified Statistical Tests (ML-20M test_s10k, n=9,801)</h2>
  <table><thead><tr><th>Comparison</th><th>Δ NDCG@10</th><th>95% Bootstrap CI</th><th>p_holm</th><th>Sig?</th></tr></thead><tbody id="stats"></tbody></table>
  <p class="foot">MovieLens 20M (Harper &amp; Konstan, 2015, DOI 10.1145/2827872) · Wikipedia CC BY-SA 4.0 · Generated offline backup (zero TMDb posters/text).</p>
</div>
<script>
const DATA = {data_json};
let curP = 'scifi', curM = 'standard';
function setPersona(p) {{ curP = p; ['scifi','drama','newbie'].forEach(k => document.getElementById('p-'+k).classList.toggle('active', k===p)); render(); }}
function setMode(m) {{ curM = m; ['std','mmr'].forEach(k => document.getElementById('m-'+k).classList.toggle('active', (k==='std'?'standard':'mmr')===m)); render(); }}
function esc(s) {{ return String(s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
function render() {{
  const p = DATA.personas[curP];
  document.getElementById('info').textContent = p.label + ' · mode=' + curM + ' · live export latency=' + p.latency_ms + ' ms · fallback=' + p.fallback_used;
  const htmlCards = p[curM].map(it => {{
    const rs = (it.reasons || []).map(r => '<li>' + esc(r.text) + '</li>').join('');
    return '<div class="card"><span class="badge">#' + it.rank + ' · ' + esc((it.genres||[]).slice(0,2).join(', ')) + '</span>' +
           '<div class="title">' + esc(it.title) + (it.year ? ' (' + it.year + ')' : '') + '</div>' +
           '<div class="meta">Score: ' + it.score.toFixed(3) + ' · ' + Math.round(it.train_pop).toLocaleString() + ' ratings · avg ' + it.shrunk_mean.toFixed(2) + '</div>' +
           '<ul>' + rs + '</ul></div>';
  }}).join('');
  document.getElementById('cards').innerHTML = htmlCards;
}}
document.getElementById('stats').innerHTML = DATA.stats.map(s =>
  '<tr><td>' + esc(s.model_a) + ' vs ' + esc(s.model_b) + '</td><td><b>' + (s.mean_diff>=0?'+':'') + s.mean_diff.toFixed(5) + '</b></td>' +
  '<td>[' + s.ci_95_low.toFixed(5) + ', ' + s.ci_95_high.toFixed(5) + ']</td><td>' + s.p_holm.toExponential(2) + '</td><td>' + (s.significant_0_05?'Yes':'No') + '</td></tr>'
).join('');
render();
</script>
</body>
</html>
"""
    out = ROOT / "reports" / "offline_demo_backup.html"
    out.write_text(page, encoding="utf-8")
    print(f"Wrote self-contained offline demo backup: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
