import numpy as np, json, pathlib
from sklearn.cluster import DBSCAN
from collections import Counter

emb = np.load("data/embeddings.npy")
docs = json.loads(pathlib.Path("data/docs.json").read_text(encoding="utf-8"))

# ทดลองหลายค่า eps แล้วเลือกตัวที่สมดุล (คลัสเตอร์ 8–30 กลุ่ม, noise < 40%)
candidates = [0.36, 0.38, 0.40, 0.42]
best = None

def score(lbl):
    from collections import Counter
    c = Counter(lbl)
    n_clusters = sum(1 for k in c if k != -1)
    noise = c.get(-1, 0) / len(lbl)
    # heuristic: ชอบคลัสเตอร์ 10–25 และ noise 0.1–0.4
    penalty = 0
    if n_clusters < 8: penalty += (8 - n_clusters)
    if n_clusters > 30: penalty += (n_clusters - 30)
    penalty += abs(noise - 0.25) * 10
    return -penalty, n_clusters, noise

for eps in candidates:
    labels = DBSCAN(eps=eps, min_samples=3, metric='cosine').fit_predict(emb)
    s = score(labels)
    if best is None or s > best[0]:
        best = (s, eps, labels)

(_, ncl, nz), best_eps, labels = best
counts = Counter(labels)
print(f"Chosen eps={best_eps:.2f} -> clusters={ncl}, noise_ratio={nz:.2%}")
print("Cluster counts (top 10):", dict(counts.most_common(10)))

# เขียน clusters.json
clusters = {}
for i, lab in enumerate(labels):
    clusters.setdefault(str(lab), []).append({
        "title": docs[i]["title"],
        "summary": docs[i]["summary"],
        "link": docs[i]["link"],
        "source": docs[i]["source"]
    })

pathlib.Path("data/clusters.json").write_text(json.dumps(clusters, ensure_ascii=False, indent=2), encoding="utf-8")
print("Saved: data/clusters.json")
