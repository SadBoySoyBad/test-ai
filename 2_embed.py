#2_embbed.py
import json
import pathlib
from sentence_transformers import SentenceTransformer
import numpy as np

latest = sorted(pathlib.Path("data").glob("news_*.json"))[-1]
print("Using file:", latest.name) #เอาไว้ดูว่าใช้ไฟล์ไหน
docs = json.loads(latest.read_text(encoding="utf-8"))

texts = [(f"{d['title']} - {d['summary']}").strip() for d in docs]
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode(
    texts,
    batch_size=64,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True,
)

np.save("data/embeddings.npy", emb)
pathlib.Path("data/docs.json").write_text(
    json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8"
)
print("Saved embeddings:", emb.shape)
