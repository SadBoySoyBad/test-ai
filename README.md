# News Clustering & Summarization Pipeline

Scripts to fetch RSS, extract full text, embed, cluster, and summarize news items. Built with Python, sentence-transformers, and HDBSCAN/DBSCAN.

## Quick Start

- Python 3.11 recommended
- Create a virtual environment and install deps

```
python -m venv .venv
. .venv/Scripts/activate  # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If Windows build fails for `hdbscan`, either install Microsoft C++ Build Tools, use conda (`conda install -c conda-forge hdbscan`), or run the DBSCAN variant (`3_cluster_dbscan.py`).

## Workflow

1) Fetch RSS items
```
python 1_fetch_rss.py
```

2) (Optional) Fetch full text for each item
```
python 1b_fetch_fulltext.py
```

3) Create embeddings
```
python 2_embed.py
# or multilingual variant
python 2_embed_multilingual.py
# or fulltext variant
python 2_embed_fulltext.py
```

4) Cluster
```
python 3_cluster.py
# or DBSCAN variant
python 3_cluster_dbscan.py
# or fulltext variant
python 3b_cluster_fulltext.py
```

5) Summarize clusters locally (HF transformers)
```
python 4_summarize_local.py
```

## Data

- Input seeds: `data/seed_rss.txt`
- Generated artifacts (JSON, NPY) are ignored by git to keep the repo small. Adjust `.gitignore` if you want to track them.

## Notes

- HTTP/2 usage requires `httpx[http2]` (already in requirements).
- All file I/O uses UTF-8 to avoid Windows encoding issues.

## License

Add your preferred license here.

