# Module 9 Class Activity: fine-tune GPT-2 on Nectar question answering
import torch

from helper_lib.llm import get_llm, get_nectar_loaders, train_llm, generate_llm_text

NUM_EXAMPLES = 2000   # Nectar question-answer pairs to use (raise if you have time)
EPOCHS = 1

device = "mps" if torch.backends.mps.is_available() else "cpu"   # Mac GPU if available
print(f"Using device: {device}")

# 2. Get the "base model"
model, tokenizer = get_llm("openai-community/gpt2", device=device)

question = "What is the capital of France?"
print("BEFORE fine-tuning:", generate_llm_text(model, tokenizer, question, device=device))

# 1. Prepare the data
train_loader, test_loader = get_nectar_loaders(tokenizer, num_examples=NUM_EXAMPLES, batch_size=4)

# 3. Training loop (like train_gpt in the GPT notebook, but on the pretrained model)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
model = train_llm(model, train_loader, test_loader, optimizer, device=device, epochs=EPOCHS)

print("AFTER fine-tuning:", generate_llm_text(model, tokenizer, question, device=device))

model.save_pretrained("models/gpt2_sft")
tokenizer.save_pretrained("models/gpt2_sft")
print("Model saved to models/gpt2_sft")
