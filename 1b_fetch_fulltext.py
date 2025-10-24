# 1b_fetch_fulltext.py
import asyncio, json, pathlib, re
import httpx
import trafilatura
from bs4 import BeautifulSoup
from readability import Document

DATA = pathlib.Path("data")
latest = sorted(DATA.glob("news_*.json"))[-1]
docs = json.loads(latest.read_text(encoding="utf-8"))

def clean_text(t: str) -> str:
    t = re.sub(r'\s+', ' ', t or '').strip()
    return t

async def fetch_one(client: httpx.AsyncClient, url: str, timeout=15):
    try:
        r = await client.get(url, timeout=timeout, follow_redirects=True, headers={
            "User-Agent": "Mozilla/5.0 (news-fulltext-fetcher)"
        })
        r.raise_for_status()
        html = r.text

        # 1) trafilatura (ดีที่สุด)
        txt = trafilatura.extract(html, include_comments=False, include_tables=False, target_language="th")
        if txt and len(clean_text(txt)) > 200:
            return clean_text(txt)

        # 2) readability + bs4 (fallback)
        doc = Document(html)
        summary_html = doc.summary()
        soup = BeautifulSoup(summary_html, "lxml")
        txt2 = clean_text(soup.get_text(" "))
        if len(txt2) > 200:
            return txt2

        # 3) bs4 ดิบๆ (สุดท้าย)
        soup2 = BeautifulSoup(html, "lxml")
        txt3 = clean_text(soup2.get_text(" "))
        return txt3[:5000]
    except Exception:
        return ""

async def main():
    out = []
    async with httpx.AsyncClient(http2=True, limits=httpx.Limits(max_connections=20)) as client:
        tasks = []
        for d in docs:
            tasks.append(fetch_one(client, d["link"]))
        texts = await asyncio.gather(*tasks)

    for d, full in zip(docs, texts):
        d2 = {**d, "content_text": full, "has_fulltext": bool(full)}
        out.append(d2)

    (DATA / "docs_full.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: data/docs_full.json ({sum(1 for x in out if x['has_fulltext'])}/{len(out)} ok)")

if __name__ == "__main__":
    asyncio.run(main())
