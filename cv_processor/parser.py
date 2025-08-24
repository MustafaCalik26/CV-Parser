import os
import re
import json
import pdfplumber
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from pdf2image import convert_from_path
from ftfy import fix_text
from transformers import pipeline
from pymongo import MongoClient
import unicodedata

try:
    import phonenumbers
    from phonenumbers import PhoneNumberMatcher
    _HAS_PHONENUMBERS = True
except Exception:
    _HAS_PHONENUMBERS = False
    def _find_phone_spans_lib(text: str):
        return []

POPPLER_BIN = r"C:\poppler-25.07.0\Library\bin"

ner = pipeline(
    "ner",
    model="savasy/bert-base-turkish-ner-cased",
    tokenizer="savasy/bert-base-turkish-ner-cased",
    aggregation_strategy="simple"
)

def normalize_text(text: str) -> str:
    text = fix_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[^\x00-\x7FğüşöçıİĞÜŞÖÇ]", "", text)
    return text

def extract_text_from_pdf(path: str) -> str:
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    if not text.strip():
        images = convert_from_path(path, poppler_path=POPPLER_BIN)
        for img in images:
            for _lang in ("tur+eng", "tur", "eng"):
                try:
                    text += pytesseract.image_to_string(img, lang=_lang) + "\n"
                    break
                except pytesseract.TesseractError:
                    continue
    return normalize_text(text)

PHONE_TAG = "[PHONE]"
EMAIL_TAG = "[EMAIL]"
LINK_TAG  = "[LINK]"    
NAME_TAG  = "[NAME]"
LOC_TAG   = "[LOCATION]"
ADDR_TAG  = "[ADDRESS]"
ID_TAG    = "[ID_NUMBER]"

TAG_PATTERN = r"\[(?:PHONE|EMAIL|LINK|NAME|LOCATION|ADDRESS|ID_NUMBER|BIRTH_DATE|BIRTH_PLACE|NATIONALITY|MARITAL_STATUS|GENDER|MILITARY_STATUS)\]"

LINKEDIN_PAT = re.compile(
    r"(?i)\b(?:https?://)?(?:[a-z0-9.-]*\.)?(linkedin\.com|lnkd\.in)/\S+\b"
)

EMAIL_PAT = re.compile(
    r"(?i)(?<!\w)([A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,})(?!\w)", re.I
)

def _normalize_separators(s: str) -> str:
    s = s.replace("–", "-").replace("—", "-").replace("·", ".").replace("•", ".")
    s = re.sub(r"[ \t]+", " ", s)
    return s

def _merge_spans(spans):
    if not spans:
        return []
    spans = sorted(spans, key=lambda x: x[0])
    merged = []
    cs, ce = spans[0]
    for s, e in spans[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    merged.append((cs, ce))
    return merged

def _mask_spans(text: str, spans, tag: str) -> str:
    if not spans:
        return text
    out = []
    last = 0
    for s, e in _merge_spans(spans):
        out.append(text[last:s])
        out.append(tag)
        last = e
    out.append(text[last:])
    return "".join(out)

def _find_phone_spans_lib(text: str):
    if not _HAS_PHONENUMBERS:
        return []
    spans = []
    for m in PhoneNumberMatcher(text, "TR"):
        num = m.raw_string
        digits = re.sub(r"\D", "", num or "")
        if len(digits) >= 10:
            spans.append((m.start, m.end))
    return spans

def _find_phone_spans_regex(text: str):
    spans = []
    patterns = [
        r"""
        (?<!\w)
        (?:\+?90|0)?                          
        [\s\-.()]*                            
        (?:\d{3}[\s\-.()]*)                   
        \d{3}[\s\-.()]*\d{2}[\s\-.()]*\d{2}   
        (?!\w)
        """,
        r"""
        (?<!\w)
        (?:\+?90|0)?[\s\-.()]*\d{10,11}
        (?!\w)
        """
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.VERBOSE):
            spans.append((m.start(), m.end()))
    return spans

def _mask_phones(text: str) -> str:
    base = _normalize_separators(text)
    spans = []
    spans.extend(_find_phone_spans_lib(base))
    spans.extend(_find_phone_spans_regex(base))
    if not spans:
        return text
    return _mask_spans(text, spans, PHONE_TAG)

def _is_valid_tckn(num: str) -> bool:
    if not (len(num) == 11 and num.isdigit() and num[0] != '0'):
        return False
    digits = list(map(int, num))
    d1 = (sum(digits[0:9:2]) * 7 - sum(digits[1:8:2])) % 10
    if d1 != digits[9]:
        return False
    d2 = sum(digits[:10]) % 10
    return d2 == digits[10]

def _mask_tckn(text: str) -> str:
    def repl(m):
        num = m.group(0)
        return ID_TAG if _is_valid_tckn(num) else num
    return re.sub(r'(?<!\d)\d{11}(?!\d)', repl, text)

def _mask_linkedin(text: str) -> str:
    return LINKEDIN_PAT.sub(LINK_TAG, text)

def _mask_with_ner(text: str) -> str:
    parts = re.split(f"({TAG_PATTERN})", text)
    for i in range(len(parts)):
        chunk = parts[i]
        if not chunk or re.fullmatch(TAG_PATTERN, chunk):
            continue
        try:
            ents = ner(chunk)
        except Exception:
            ents = []
        for ent in ents:
            word = ent.get("word", "").strip()
            label = ent.get("entity_group", "")
            if not word or len(word) < 2:
                continue
            if label == "PER":
                tag = NAME_TAG
                esc = re.escape(word)
                chunk = re.sub(rf"\b{esc}\b", tag, chunk)
            elif label in ("LOC", "GPE"):
                tag = LOC_TAG
                esc = re.escape(word)
                chunk = re.sub(rf"\b{esc}\b", tag, chunk)
        parts[i] = chunk
    return "".join(parts)

COMMON_EXCLUDE_TOKENS = set([
    "Üniversitesi","Universitesi","Üniversite","Universite",
    "Fakültesi","Fakultesi","Bölümü","Bolumu","Mühendisliği","Muhendisligi",
    "Lisesi","Lise","Şirketi","Sirketi","A.Ş.","AS","A.S.","AŞ","AS.",
    "Ltd","Limited","Anonim","Holding","Department","Engineering","Software",
    "Curriculum","Vitae","CV","Ozgecmis","Özgeçmiş","OZGECMIS","Basvuru","Başvuru"
])

JOB_WORDS = set([
    "Yazılım","Yazilim","Mühendisi","Muhendisli","Müdür","Mudur","Stajyer",
    "Kıdemli","Kidemli","Uzman","Junior","Senior","Lead","Manager","Direktör","Direktor"
])

def _is_probable_name_line(line: str) -> bool:
    s = line.strip()
    if not (2 <= len(s) <= 60):
        return False
    if re.search(r"\d|@|https?://", s):
        return False
    for tok in COMMON_EXCLUDE_TOKENS:
        if tok in s:
            return False
    words = [w for w in re.split(r"\s+", s) if w]
    if not (2 <= len(words) <= 3):
        return False
    for w in words:
        if not re.match(r"^[A-Za-zÇĞİÖŞÜçğıöşü'-]+$", w):
            return False
        if not (w[0].isupper() and (len(w) == 1 or w[1:] == w[1:].lower())):
            return False
        if w in JOB_WORDS:
            return False
    return True

def _candidate_name_from_email(text: str):
    m = re.search(r"([A-Z0-9._%+-]+)@[A-Z0-9.-]+\.[A-Z]{2,}", text, re.I)
    if not m:
        return None
    local = m.group(1)
    parts = re.split(r"[._\-]+", local)
    parts = [p for p in parts if 2 <= len(p) <= 20]
    if len(parts) >= 2:
        name = parts[0].capitalize()
        surname = parts[1].capitalize()
        return f"{name} {surname}"
    return None

def _mask_name_fallback(text: str) -> str:
    lines = text.splitlines()
    header = lines[:8]
    for ln in header:
        if _is_probable_name_line(ln):
            esc = re.escape(ln.strip())
            text = re.sub(rf"(?m)^{esc}$", NAME_TAG, text)
            return text
    cand = _candidate_name_from_email(text)
    if cand:
        esc = re.escape(cand)
        text = re.sub(rf"\b{esc}\b", NAME_TAG, text)
    return text

ADDRESS_HINTS = r"(Mah\.?|Mahalle|Cad\.?|Caddesi|Sok\.?|Sk\.?|Blv\.?|Bulvar|No[:\s]*\d+|Daire|Apt\.?|Kat[:\s]*\d+|\b\d{5}\b)"
def _mask_address_fallback(text: str) -> str:
    return re.sub(rf"(?im)^.*\b{ADDRESS_HINTS}\b.*$", ADDR_TAG, text)

def hybrid_anonymize(text: str) -> str:
    text = fix_text(text)
    text = _normalize_separators(text)
    text = _mask_tckn(text)
    text = _mask_phones(text)
    text = EMAIL_PAT.sub(EMAIL_TAG, text)
    text = _mask_linkedin(text)
    text = _mask_with_ner(text)
    text = _mask_name_fallback(text)
    text = _mask_address_fallback(text)
    return text.strip()

def save_to_json(text: str, filename: str):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    output_path = os.path.join(base_dir, "data", "json_output", filename.replace(".pdf", ".json"))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"clean_content": text}, f, ensure_ascii=False, indent=2)
    print(f"📄 Kaydedildi → {output_path}")

def save_to_mongodb(filename: str, text: str):
    uri = "mongodb+srv://calikm1975:Mustafa09@cvdatabase.nmupfwu.mongodb.net/?retryWrites=true&w=majority&appName=cvdatabase"
    try:
        client = MongoClient(uri)
        client.cv_database.anonymized_cvs.insert_one({"filename": filename, "clean_content": text})
        print(f"✅ MongoDB’ye kaydedildi → {filename}")
    except Exception as e:
        print(f"⚠ MongoDB hatası: {e}")

if __name__ == "__main__":
    pdf_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'cv_pdfs'))
    for filename in os.listdir(pdf_folder):
        if filename.lower().endswith(".pdf"):
            print(f"\n📂 İşleniyor: {filename}")
            pdf_path = os.path.join(pdf_folder, filename)
            raw_text = extract_text_from_pdf(pdf_path)
            clean_text = hybrid_anonymize(raw_text)
            save_to_json(clean_text, filename)
            save_to_mongodb(filename, clean_text)
