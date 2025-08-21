# infer_t5.py
from transformers import T5ForConditionalGeneration, T5TokenizerFast
import torch

MODEL_DIR = "./t5-finetuned"
TASK_PREFIX = "anonymize: "
MAX_IN_LEN = 512

# Model ve tokenizer'ı yükle
tokenizer = T5TokenizerFast.from_pretrained(MODEL_DIR, local_files_only=True)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR, local_files_only=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def anonymize(text: str) -> str:
    src = TASK_PREFIX + text
    enc = tokenizer(src, return_tensors="pt", truncation=True, max_length=MAX_IN_LEN).to(device)
    with torch.no_grad():
        out_ids = model.generate(
            **enc,
            max_new_tokens=256,   # çıktı uzunluğu için daha güvenilir
            num_beams=1,          # önce 1 kalsın, hız + deterministiklik
            early_stopping=True
        )
    return tokenizer.decode(out_ids[0], skip_special_tokens=True)

if __name__ == "__main__":
    input_text = """Aşağıdaki özgeçmişten kişisel bilgileri anonimleştir:

Özgeçmiş
Ad Soyad: DEFNE YILMAZ
Telefon: 05123456789
E-posta: example@gmail.com
Adres: Üsküdar/İstanbul

"""

    result = anonymize(input_text)
    print("\n📥 Girdi:")
    print(input_text)
    print("\n📤 Modelin Anonimleştirdiği Çıktı:")
    print(result)
