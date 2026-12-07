# Assignment 5: RL post-training of the Module 9 model so answers start with
# "That is a great question" and end with "let me know if you have any other questions"
import copy
import random

import matplotlib
matplotlib.use("Agg")   # save the plot to a file instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import torch

from helper_lib.llm import get_llm, get_nectar_questions, generate_llm_text
from helper_lib.rl import format_reward, rl_train_step

STEPS = 300          # policy-gradient updates (one question each)
SAMPLES = 8          # answers sampled per question (episodes per update)
MAX_NEW_TOKENS = 96  # answer length during RL (short = fast)
LR = 2e-5
KL_COEF = 0.02
START_FROM = "models/gpt2_rl"   # run 2: continue from the run-1 RL model

random.seed(0)
torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

policy_model, tokenizer = get_llm(START_FROM, device=device)
ref_model = copy.deepcopy(policy_model).eval()          # frozen copy for the KL penalty
for p in ref_model.parameters():
    p.requires_grad_(False)

questions = get_nectar_questions(num_questions=220)     # unseen during fine-tuning
train_questions, test_questions = questions[:200], questions[200:]
print(f"{len(train_questions)} training questions, {len(test_questions)} test questions")


def report(title):
    print(f"\n===== {title} =====")
    total = 0.0
    for q in test_questions[:5]:
        ans = generate_llm_text(policy_model, tokenizer, q, max_new_tokens=MAX_NEW_TOKENS, device=device)
        r, _, _ = format_reward(ans)
        total += r
        print(f"Q: {q}\nA: {ans}\n   reward = {r:.2f}\n")
    print(f"average reward on 5 test questions: {total / 5:.2f} (max 5.5)")


report("BEFORE RL")

optimizer = torch.optim.Adam(policy_model.parameters(), lr=LR)
history = {"reward": [], "success": [], "kl": []}
for step in range(1, STEPS + 1):
    question = random.choice(train_questions)
    out = rl_train_step(policy_model, ref_model, tokenizer, optimizer, question, device=device,
                        samples=SAMPLES, max_new_tokens=MAX_NEW_TOKENS, kl_coef=KL_COEF)
    for k in history:
        history[k].append(out[k])
    if step % 10 == 0:
        print(f"step {step}/{STEPS} - reward {np.mean(history['reward'][-10:]):.2f} - "
              f"success {np.mean(history['success'][-10:]):.2f} - kl {out['kl']:.2f}")
    if step % 50 == 0:
        print(f"   best answer: {out['example'][:150]!r}")

report("AFTER RL")

policy_model.save_pretrained("models/gpt2_rl")
tokenizer.save_pretrained("models/gpt2_rl")
print("Model saved to models/gpt2_rl")

# learning curve (same idea as plot_rewards in the Module 11 notebook)
def moving_average(values, window=20):
    if len(values) < window:
        return np.array(values)
    return np.convolve(values, np.ones(window) / window, mode="valid")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history["reward"], alpha=0.3, label="raw")
axes[0].plot(moving_average(history["reward"]), lw=2, label="20-step average")
axes[0].set_title("Mean reward per update (max 5.5)"); axes[0].set_xlabel("Step"); axes[0].legend()
axes[1].plot(moving_average(history["success"]), lw=2, color="green")
axes[1].set_ylim(-0.02, 1.02)
axes[1].set_title("Success rate: exact start AND end phrase"); axes[1].set_xlabel("Step")
plt.tight_layout()
plt.savefig("samples/a5_rl_rewards.png")
print("Learning curve saved to samples/a5_rl_rewards.png")
