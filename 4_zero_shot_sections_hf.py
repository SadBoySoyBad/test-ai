# 4_zero_shot_sections_hf.py
# Zero-shot จัดหมวดข่าวด้วย XLM-RoBERTa (รองรับภาษาไทย)
# แนะนำติดตั้ง: pip install -U transformers protobuf sentencepiece

import json
import pathlib
from typing import List, Dict
from collections import Counter

from transformers import pipeline, AutoTokenizer

DATA = pathlib.Path("data")
INPUT_FILE = DATA / "docs_full.json"                  # อ่านจากไฟล์ที่ดึง full text แล้ว
OUTPUT_FILE = DATA / "docs_full_labeled.json"         # ไฟล์ลิสต์ข่าว (เข้ากันได้กับของเดิม)
OUTPUT_WITH_SUM = DATA / "docs_full_labeled_with_summary.json"  # ไฟล์รวม data+summary

MODEL_ID = "joeddav/xlm-roberta-large-xnli"

LABELS: List[str] = [
    "การเมือง",
    "เศรษฐกิจ/การเงิน",
    "ต่างประเทศ",
    "วิทยาศาสตร์/เทคโนโลยี",
    "สังคม/อาชญากรรม",
    "บันเทิง",
    "กีฬา",
    "ภาครัฐ/นโยบาย",
    "สิ่งแวดล้อม",
    "สุขภาพ",
]

CONF_TH = 0.45       # ต่ำกว่านี้จะเป็น "อื่นๆ/ตรวจสอบเพิ่ม"
MAX_CHARS = 1300     # ตัดความยาวอินพุตต่อข่าวเพื่อความเร็ว/แรม


def load_docs(path: pathlib.Path):
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์อินพุต: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def make_text(record: dict) -> str:
    raw = (record.get("content_text") or "").strip()
    if not raw:
        raw = (record.get("title") or "").strip()
    return raw[:MAX_CHARS] if raw else ""


def summarize_counts(items: List[Dict]) -> Dict[str, int]:
    cnt = Counter(d.get("pred_section", "อื่นๆ/ตรวจสอบเพิ่ม") for d in items)
    # จัดเรียงตามจำนวนมาก→น้อย
    return dict(sorted(cnt.items(), key=lambda x: x[1], reverse=True))


def main():
    docs = load_docs(INPUT_FILE)

    # บังคับใช้ slow tokenizer เพื่อเลี่ยงการต้องติดตั้ง tiktoken
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=False)

    clf = pipeline(
        task="zero-shot-classification",
        model=MODEL_ID,
        tokenizer=tokenizer,
        device=-1,  # CPU
    )

    labeled = []
    for d in docs:
        text = make_text(d)
        if not text:
            d["pred_section"] = "อื่นๆ/ตรวจสอบเพิ่ม"
            d["pred_score"] = 0.0
            labeled.append(d)
            continue

        res = clf(
            text,
            candidate_labels=LABELS,
            hypothesis_template="ข่าวนี้เป็นหมวด {}.",
            multi_label=False,
        )
        top_label = res["labels"][0]
        top_score = float(res["scores"][0])

        if top_score < CONF_TH:
            top_label = "อื่นๆ/ตรวจสอบเพิ่ม"

        d["pred_section"] = top_label
        d["pred_score"] = round(top_score, 3)
        labeled.append(d)

    # ไฟล์เดิม: เก็บเป็นลิสต์เหมือนเดิม (ไม่ทำให้ pipeline เดิมพัง)
    OUTPUT_FILE.write_text(json.dumps(labeled, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {OUTPUT_FILE}  (labeled {len(labeled)} items)")

    # ต่อท้ายสรุป (สร้างไฟล์ใหม่ที่รวมทั้ง data+summary)
    summary = {
        "counts_by_section": summarize_counts(labeled),
        "total_items": len(labeled),
        "threshold": CONF_TH,
    }
    combined = {
        "data": labeled,
        "summary": summary,
    }
    OUTPUT_WITH_SUM.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {OUTPUT_WITH_SUM}")

    # แสดงสรุปบนหน้าจอ
    print("\nสรุปจำนวนข่าวต่อหมวด:")
    for sec, c in summary["counts_by_section"].items():
        print(f"- {sec}: {c}")
    print(f"รวมทั้งหมด: {summary['total_items']} ข่าว")


if __name__ == "__main__":
    main()
