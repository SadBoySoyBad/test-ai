# 2_embed_fulltext.py
import json, pathlib
import numpy as np
from sentence_transformers import SentenceTransformer

DATA = pathlib.Path("data")
docs = json.loads((DATA / "docs_full.json").read_text(encoding="utf-8"))

# ถ้าใช้ E5 แนะนำเติม prefix "passage: " ตาม paper (ช่วย retrieval/semantic)
def build_text(d):
    body = (d.get("content_text") or "").strip()
    body = body[:2000]  # จำกัดความยาวเพื่อความเร็ว/แรม
    return f"passage: {d['title'].strip()} — {body}"

texts = [build_text(d) for d in docs]

# โมเดล multilingual คุณภาพดีสำหรับไทย
model = SentenceTransformer("intfloat/multilingual-e5-base")
emb = model.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=True)

np.save(DATA / "embeddings_full.npy", emb)
print("Saved:", emb.shape)
