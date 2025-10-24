#2_embed_multilingual.py
import json, pathlib, numpy as np
from sentence_transformers import SentenceTransformer

latest = sorted(pathlib.Path("data").glob("news_*.json"))[-1]
docs = json.loads(latest.read_text(encoding="utf-8"))

texts = [f"{d['title']} - {d['summary']}" for d in docs]

# โมเดลไทย/หลายภาษา (แยกประเด็นข่าวไทยดีกว่า MiniLM อังกฤษ)
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
emb = model.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True)

np.save("data/embeddings.npy", emb)
pathlib.Path("data/docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
print("Saved embeddings:", emb.shape, "using multilingual model")
