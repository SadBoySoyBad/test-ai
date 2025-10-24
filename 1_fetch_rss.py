import feedparser, json, time, pathlib, re, html

DATA_DIR = pathlib.Path("data")
DATA_DIR.mkdir(exist_ok=True)

lines = DATA_DIR.joinpath("seed_rss.txt").read_text(encoding="utf-8").splitlines()

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) NewsLab/1.0"}
items = []
per_source = {}

def looks_url(s: str) -> bool:
    return re.match(r"^https?://", s, flags=re.I) is not None

def get_text(e, *keys):
    for k in keys:
        v = e.get(k)
        if v:
            return str(v)
    return ""

for raw in lines:
    s = raw.strip()
    if not s:
        continue

    # ถ้าเป็นข้อความเฉย ๆ (ไม่ใช่ URL) → print เฉย ๆ
    if not looks_url(s):
        print(s)
        continue

    url = s
    fp = feedparser.parse(url, request_headers=UA)
    n = 0
    for e in fp.entries[:80]:
        title = html.unescape(get_text(e, "title")).strip()
        summary = html.unescape(get_text(e, "summary", "description")).strip()
        if not summary:
            content = e.get("content")
            if isinstance(content, list) and content:
                summary = html.unescape(content[0].get("value", "")).strip()
        if not summary:
            summary = title

        link = get_text(e, "link").strip()
        published = get_text(e, "published", "updated", "pubDate").strip()
        if not title or not link:
            continue

        items.append({
            "source": url,
            "title": title,
            "summary": summary,
            "link": link,
            "published": published
        })
        n += 1

    per_source[url] = n
    print(f"[OK] {url} -> {n} items")

# dedup by link
seen, deduped = set(), []
for it in items:
    k = it["link"]
    if k in seen:
        continue
    seen.add(k)
    deduped.append(it)

print(f"Collected: {len(deduped)} (before dedup: {len(items)})")

ts = int(time.time())
outpath = DATA_DIR / f"news_{ts}.json"
outpath.write_text(json.dumps(deduped, ensure_ascii=False, indent=2), encoding="utf-8")
print("Saved:", str(outpath))
