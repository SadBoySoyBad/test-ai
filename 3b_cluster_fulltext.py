# 3b_cluster_fulltext.py (เวอร์ชันจูน)
import numpy as np, json, pathlib
import hdbscan
from collections import Counter

DATA = pathlib.Path("data")
emb = np.load(DATA / "embeddings_full.npy")
docs = json.loads((DATA / "docs_full.json").read_text(encoding="utf-8"))

# กดเข้มขึ้น + ใช้ cosine + ช่วยแตกคลัสเตอร์ใหญ่
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=8,
    min_samples=5,
    metric='euclidean',              # เปลี่ยนกลับมา euclidean
    cluster_selection_epsilon=0.05,  # ปรับได้ 0.02–0.08
)


labels = clusterer.fit_predict(emb)
counts = Counter(labels)
noise = counts.get(-1, 0)
noise_ratio = round(100 * noise / len(labels), 2)
print("Cluster counts:", dict(counts))
print(f"Noise: {noise} / {len(labels)} = {noise_ratio}%")

# บันทึกผล
clusters = {}
for i, lab in enumerate(labels):
    clusters.setdefault(str(lab), []).append({
        "title": docs[i]["title"],
        "summary": docs[i].get("summary"),
        "link": docs[i]["link"],
        "source": docs[i]["source"],
        "section": docs[i].get("section"),
        "has_fulltext": docs[i].get("has_fulltext", False)
    })
(DATA / "clusters_full.json").write_text(json.dumps(clusters, ensure_ascii=False, indent=2), encoding="utf-8")
print("Saved: data/clusters_full.json")

# แสดง top-5 คลัสเตอร์ใหญ่สุด เพื่อเช็คเร็วๆ ว่ารวมมั่วไหม
top = sorted([(k, len(v)) for k,v in clusters.items() if k != "-1"], key=lambda x: x[1], reverse=True)[:5]
print("\nTop clusters:", top)
for cid, sz in top:
    print(f"\n== Cluster {cid} | size={sz} ==")
    for item in clusters[cid][:5]:
        print(" -", item["title"], f"[{item.get('source','?')}]")
