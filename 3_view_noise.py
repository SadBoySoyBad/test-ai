import json
import pathlib

# โหลดไฟล์ clusters.json
clusters_path = pathlib.Path("data/clusters.json")
clusters = json.loads(clusters_path.read_text(encoding="utf-8"))

# ดูว่ามีคลัสเตอร์ -1 ไหม
noise = clusters.get("-1", [])

if not noise:
    print("✅ ไม่มีข่าวที่เป็น noise (ทุกข่าวถูกจัดกลุ่มหมดแล้ว!)")
else:
    print(f"🗞️ ข่าวที่ไม่ได้ถูกจัดเข้ากลุ่ม (Noise): {len(noise)} ข่าว\n")

    # แสดงเฉพาะ 20 ข่าวแรก (กันจอเละ)
    for i, item in enumerate(noise[:20], start=1):
        print(f"{i}. {item['title']}")
        print(f"   แหล่งข่าว: {item['source']}")
        print(f"   ลิงก์: {item['link']}\n")

    if len(noise) > 20:
        print(f"... (แสดง 20 จาก {len(noise)} ข่าวทั้งหมด)")
