import os
from datasets import load_dataset
from transformers import (
    T5ForConditionalGeneration,
    T5TokenizerFast,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import torch

MODEL_NAME = "t5-small"
TASK_PREFIX = "anonymize: "
MAX_IN_LEN = 512
MAX_OUT_LEN = 512


tokenizer = T5TokenizerFast.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)


train_file = os.path.join("data", "train.jsonl")
dataset = load_dataset("json", data_files=train_file, split="train")


dataset = dataset.select(range(min(3, len(dataset))))


def preprocess(example):
    src = TASK_PREFIX + example["input"]
    tgt = example["output"]

    
    model_inputs = tokenizer(
        src,
        max_length=MAX_IN_LEN,
        padding="max_length",
        truncation=True,
    )

    
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            tgt,
            max_length=MAX_OUT_LEN,
            padding="max_length",
            truncation=True
        )["input_ids"]

    pad_id = tokenizer.pad_token_id
    labels = [tok if tok != pad_id else -100 for tok in labels]
    model_inputs["labels"] = labels

    return model_inputs

tokenized = dataset.map(preprocess, remove_columns=dataset.column_names)

collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    label_pad_token_id=-100,
)


training_args = Seq2SeqTrainingArguments(
    output_dir="./t5-overfit",
    overwrite_output_dir=True,
    num_train_epochs=10,          
    per_device_train_batch_size=1,
    learning_rate=5e-4,
    logging_steps=1,
    save_strategy="no",
    predict_with_generate=True,
    fp16=False,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    data_collator=collator,
)


trainer.train()


def quick_check():
    model.eval()
    for i in range(len(dataset)):
        src = TASK_PREFIX + dataset[i]["input"]
        tgt = dataset[i]["output"]
        enc = tokenizer(src, return_tensors="pt", truncation=True, max_length=MAX_IN_LEN).to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**enc, max_new_tokens=256, num_beams=1)
        pred = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        print("="*50)
        print("INPUT:\n", dataset[i]["input"])
        print("\nEXPECTED:\n", tgt)
        print("\nPREDICTED:\n", pred)

quick_check()
