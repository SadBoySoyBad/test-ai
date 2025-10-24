import numpy as np, json, pathlib
import hdbscan
from collections import Counter

emb = np.load("data/embeddings.npy")
docs = json.loads(pathlib.Path("data/docs.json").read_text(encoding="utf-8"))

clusterer = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=3, metric='euclidean')
labels = clusterer.fit_predict(emb)

counts = Counter(labels)
print("Cluster counts:", dict(counts))

clusters = {}
for i, lab in enumerate(labels):
    clusters.setdefault(str(lab), []).append({
        "title": docs[i]["title"],
        "summary": docs[i]["summary"],
        "link": docs[i]["link"],
        "source": docs[i]["source"]
    })

pathlib.Path("data/clusters.json").write_text(
    json.dumps(clusters, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("Saved: data/clusters.json")
