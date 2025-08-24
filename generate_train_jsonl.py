import os
import json
import re

from cv_processor.parser import extract_text_from_pdf as extract_text
from cv_processor.parser import hybrid_anonymize as deep_anonymize

input_prompt = "Aşağıdaki özgeçmişten kişisel bilgileri anonimleştir:\n\n"

pdf_dir = "data/cv_pdfs"
output_file = "data/train.jsonl"

def is_valid_pair(raw, anon):
    if len(raw.strip()) < 100 or len(anon.strip()) < 100:
        return False
    if raw.strip() == anon.strip():
        return False
    tag_re = r"\[(NAME|EMAIL|PHONE|ADDRESS|LOCATION|BIRTH_DATE|NATIONALITY|GENDER|MARITAL_STATUS|LINK|ID_NUMBER)\]"
    if not re.search(tag_re, anon):
        return False
    if not any(tag in anon for tag in ["[NAME]", "[PHONE]", "[EMAIL]"]):
        return False
    return True

os.makedirs(os.path.dirname(output_file), exist_ok=True)

with open(output_file, "w", encoding="utf-8") as out_f:
    for filename in os.listdir(pdf_dir):
        if filename.lower().endswith(".pdf"):
            filepath = os.path.join(pdf_dir, filename)
            try:
                original_text = extract_text(filepath).strip()
                anonymized_text = deep_anonymize(original_text).strip()

                if is_valid_pair(original_text, anonymized_text):
                    example = {
                        "input": input_prompt + original_text,
                        "output": anonymized_text
                    }
                    out_f.write(json.dumps(example, ensure_ascii=False) + "\n")
                    print(f"[✓] {filename} işlendi.")
                else:
                    print(f"[!] {filename} geçersiz veri içeriyor, atlandı.")
            except Exception as e:
                print(f"[X] {filename} hata: {e}")
