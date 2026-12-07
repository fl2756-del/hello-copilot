# ---------- Module 9 Class Activity + Assignment 5: GPT-2 helpers ----------
# Everything that touches the HuggingFace GPT-2 model lives in this one file:
#   get_llm            -> load GPT-2 (or our saved fine-tuned copy) + its tokenizer
#   get_nectar_loaders -> Nectar question-answer data as train/test DataLoaders (Module 9 step 1)
#   get_nectar_questions -> plain questions used as RL prompts (Assignment 5)
#   train_llm          -> supervised fine-tuning loop (Module 9 step 3, like train_gpt in the GPT notebook)
#   generate_llm_text  -> answer one question (used by the API and the RL scripts)
import math
import re

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"


def get_llm(name_or_path="openai-community/gpt2", device="cpu"):
    # name_or_path: "openai-community/gpt2" (the base model, downloaded from HuggingFace)
    #               or a folder we saved ourselves, e.g. "models/gpt2_sft"
    tokenizer = AutoTokenizer.from_pretrained(name_or_path)
    tokenizer.pad_token = tokenizer.eos_token          # GPT-2 has no pad token, reuse <|endoftext|>
    model = AutoModelForCausalLM.from_pretrained(name_or_path).to(device)
    model.config.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


def _iter_nectar_pairs(max_question_chars=400):
    # Stream Nectar (no need to download the whole 180k-row file) and yield (question, best answer)
    # for single-turn conversations. Nectar prompts look like "\n\nHuman: ...\n\nAssistant:".
    ds = load_dataset("berkeley-nest/Nectar", split="train", streaming=True)
    for row in ds:
        prompt = row["prompt"]
        if prompt.count("Human:") != 1:
            continue
        question = prompt.split("Human:", 1)[1].split("Assistant:", 1)[0].strip()
        if not question or len(question) > max_question_chars:
            continue
        best = min(row["answers"], key=lambda a: a["rank"])    # rank 1 = best answer
        answer = best["answer"].strip()
        if answer:
            yield question, answer


def get_nectar_loaders(tokenizer, num_examples=2000, batch_size=4, max_length=256, test_fraction=0.1):
    texts = []
    for question, answer in _iter_nectar_pairs():
        texts.append(PROMPT_TEMPLATE.format(question=question) + " " + answer + tokenizer.eos_token)
        if len(texts) >= num_examples:
            break

    enc = tokenizer(texts, truncation=True, max_length=max_length,
                    padding="max_length", return_tensors="pt")
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100      # padding never counts in the loss (like ignore_index=0)

    rows = list(zip(enc["input_ids"], enc["attention_mask"], labels))
    n_test = max(1, int(len(rows) * test_fraction))
    train_rows, test_rows = rows[n_test:], rows[:n_test]
    train_loader = DataLoader(train_rows, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_rows, batch_size=batch_size, shuffle=False)
    print(f"Nectar: {len(train_rows)} train / {len(test_rows)} test examples")
    return train_loader, test_loader


def get_nectar_questions(num_questions=200, skip=2000, max_question_chars=200):
    # Questions the SFT model never saw (we skip the first `skip` pairs used for fine-tuning).
    questions = []
    for i, (question, _) in enumerate(_iter_nectar_pairs(max_question_chars=max_question_chars)):
        if i < skip:
            continue
        questions.append(question)
        if len(questions) >= num_questions:
            break
    return questions


@torch.no_grad()
def evaluate_llm(model, data_loader, device="cpu", max_batches=40):
    model.eval()
    total, n = 0.0, 0
    for i, (input_ids, attention_mask, labels) in enumerate(data_loader):
        if i >= max_batches:
            break
        out = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
                    labels=labels.to(device))
        total += out.loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


def train_llm(model, train_loader, test_loader, optimizer, device="cpu", epochs=1):
    model.to(device)
    for epoch in range(epochs):
        model.train()
        running = []
        for step, (input_ids, attention_mask, labels) in enumerate(train_loader, start=1):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()                                   # 1. reset gradients
            out = model(input_ids=input_ids, attention_mask=attention_mask,
                        labels=labels)                              # 2. forward (HF computes the shifted cross-entropy)
            out.loss.backward()                                     # 3. backpropagation
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()                                        # 4. update weights

            running.append(out.loss.item())
            if step % 50 == 0:
                avg = sum(running[-50:]) / len(running[-50:])
                print(f"  epoch {epoch + 1} step {step}/{len(train_loader)} - loss {avg:.3f} (ppl {math.exp(avg):.1f})")
        val = evaluate_llm(model, test_loader, device)
        print(f"Epoch {epoch + 1}/{epochs} - train loss {sum(running) / len(running):.3f} - "
              f"test loss {val:.3f} (ppl {math.exp(val):.1f})")
    return model


@torch.no_grad()
def generate_llm_text(model, tokenizer, question, max_new_tokens=60, device="cpu",
                      temperature=0.7, top_k=50):
    model.eval()
    prompt = PROMPT_TEMPLATE.format(question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                            temperature=temperature, top_k=top_k,
                            pad_token_id=tokenizer.eos_token_id)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
