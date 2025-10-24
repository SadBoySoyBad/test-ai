import json, pathlib
clusters = json.loads(pathlib.Path("data/clusters.json").read_text(encoding="utf-8"))
for cid, items in sorted(clusters.items(), key=lambda x: -len(x[1]))[:5]:
    print(f"\nCluster {cid} ({len(items)} items)")
    for art in items[:5]:
        print(" -", art["title"])

