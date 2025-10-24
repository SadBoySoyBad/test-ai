import json, pathlib
from transformers import pipeline

clusters = json.loads(pathlib.Path("data/clusters.json").read_text(encoding="utf-8"))

def join_cluster_items(items, k=8):
    items = items[:k]
    return "\n".join([f"- {it['title']}" for it in items])

summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device_map="auto")

out = {}
for lab, items in clusters.items():
    if lab == "-1":
        continue
    text = join_cluster_items(items)
    summary = summarizer(text, max_length=110, min_length=40, do_sample=False)[0]["summary_text"]
    out[lab] = {"summary": summary, "n_items": len(items)}

pathlib.Path("data/cluster_summaries_local.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("Saved: data/cluster_summaries_local.json")
