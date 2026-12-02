"""One-off survey of candidate test datasets for Card vs Reality.

Usage: python3 -I survey.py <out_dir>
Fetches only metadata, the card, and dataset-viewer summary endpoints. Never fetches rows.
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = "card-vs-reality-survey/0.1"
CANDIDATES = [
    ("stanfordnlp/imdb", "popular"),
    ("uoft-cs/cifar10", "popular-image"),
    ("rajpurkar/squad", "popular"),
    ("ylecun/mnist", "popular-image"),
    ("fancyzhx/ag_news", "popular"),
    ("cornell-movie-review-data/rotten_tomatoes", "popular"),
    ("dair-ai/emotion", "popular"),
    ("openai/gsm8k", "popular"),
    ("nyu-mll/glue", "multi-config"),
    ("aps/super_glue", "multi-config"),
    ("Helsinki-NLP/opus-100", "multi-config"),
    ("PolyAI/minds14", "audio-multilingual"),
    ("winvoker/turkish-sentiment-analysis-dataset", "non-english"),
    ("pythainlp/wisesight_sentiment", "non-english"),
    ("hezarai/sentiment-dksf", "non-english"),
    ("ai-forever/kinopoisk-sentiment-classification", "non-english"),
    ("shmuhammad/AfriSenti-twitter-sentiment", "non-english"),
    ("Sp1786/multiclass-sentiment-analysis-dataset", "community"),
    ("Recognai/sentiment-banking", "community"),
    ("TimKoornstra/financial-tweets-sentiment", "community"),
    ("Jean-Baptiste/financial_news_sentiment", "community"),
    ("FinGPT/fingpt-sentiment-train", "community"),
    ("carant-ai/english_sentiment_dataset", "community"),
    ("AI-Lab-Makerere/beans", "image"),
    ("mozilla-foundation/common_voice_17_0", "edge-moved"),
    ("bigcode/the-stack", "edge-gated"),
    ("TilQazyna/til-kk-sentiment-v1", "edge-gated"),
    ("HuggingFaceFW/fineweb", "edge-huge"),
    ("allenai/c4", "edge-huge"),
    ("Shayanvsf/US_Airline_Sentiment", "community"),
]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8", "replace"), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), time.time() - t0
    except Exception as e:  # network errors
        return -1, repr(e), time.time() - t0


def prose_of(readme):
    if readme.startswith("---"):
        parts = readme.split("---", 2)
        readme = parts[2] if len(parts) == 3 else ""
    # drop fenced code and bibtex blocks: numbers in citations are not claims
    readme = re.sub(r"```.*?```", "", readme, flags=re.S)
    return readme


NUM_CLAIM = re.compile(
    r"\b\d[\d,.]*\s*(k|K|M|B|million|billion|thousand)?\s*"
    r"(examples|rows|samples|images|sentences|pairs|reviews|tweets|questions|instances|"
    r"documents|utterances|hours|classes|labels|languages|tokens|words|MB|GB|KB)\b"
)


def survey(item):
    ds, cat = item
    out = {"dataset": ds, "category": cat}
    st, body, _ = get(f"https://huggingface.co/api/datasets/{ds}")
    out["meta_status"] = st
    if st == 200:
        m = json.loads(body)
        cd = m.get("cardData") or {}
        out.update(
            gated=m.get("gated"),
            sha=(m.get("sha") or "")[:12],
            last_modified=(m.get("lastModified") or "")[:10],
            license=cd.get("license"),
            language=cd.get("language"),
            task_categories=cd.get("task_categories"),
            size_categories=cd.get("size_categories"),
        )
    st, readme, _ = get(f"https://huggingface.co/datasets/{ds}/raw/main/README.md")
    out["readme_status"] = st
    if st == 200:
        prose = prose_of(readme)
        out["prose_chars"] = len(prose)
        out["template_placeholders"] = prose.count("[More Information Needed]")
        out["numeric_claim_hits"] = len(NUM_CLAIM.findall(prose))
    st, body, _ = get(f"https://datasets-server.huggingface.co/is-valid?dataset={ds}")
    out["is_valid_status"] = st
    if st == 200:
        v = json.loads(body)
        out["viewer"] = v.get("viewer")
        out["statistics"] = v.get("statistics")
    st, body, _ = get(f"https://datasets-server.huggingface.co/size?dataset={ds}")
    out["size_status"] = st
    if st == 200:
        s = json.loads(body)
        d = s.get("size", {}).get("dataset", {})
        out["num_rows"] = d.get("num_rows")
        out["size_partial"] = s.get("partial")
        out["n_configs"] = len(s.get("size", {}).get("configs", []))
        out["n_splits"] = len(s.get("size", {}).get("splits", []))
    else:
        try:
            out["size_error"] = json.loads(body).get("error", "")[:80]
        except Exception:
            out["size_error"] = body[:80]
    return out


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(survey, CANDIDATES))
    (out_dir / "survey.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(
            f"{r['dataset'][:48]:48} {r['category'][:18]:18} meta={r.get('meta_status')} "
            f"gated={r.get('gated')} viewer={r.get('viewer')} stats={r.get('statistics')} "
            f"rows={r.get('num_rows')} partial={r.get('size_partial')} cfg={r.get('n_configs')} "
            f"prose={r.get('prose_chars')} tmpl={r.get('template_placeholders')} "
            f"numclaims={r.get('numeric_claim_hits')} lic={r.get('license')} "
            f"lang={r.get('language')} size={r.get('size_categories')} "
            f"err={r.get('size_error', '')}"
        )


if __name__ == "__main__":
    main()
