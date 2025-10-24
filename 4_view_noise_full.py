# 4_view_noise_full.py
import json, pathlib

clusters = json.loads(pathlib.Path("data/clusters_full.json").read_text(encoding="utf-8"))
noise = clusters.get("-1", [])
print(f"🗞️ ข่าวเดี่ยววันนี้ (noise): {len(noise)} ข่าว\n")
for i, item in enumerate(noise[:30], start=1):
    print(f"{i}. {item['title']}  [{item.get('source','?')}]")
    print(f"   {item['link']}\n")
