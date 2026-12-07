# ---------- Assignment 5: RL post-training of the Module 9 GPT-2 model ----------
# Same recipe as the Module 11 notebook (11/Module_10_ReinforcementLearningAndLLM.ipynb):
#   state  = question + words generated so far
#   action = next token
#   reward = given once, at the end of the answer, by a rule (format_reward) - no labelled data
#   update = REINFORCE / simplest policy gradient, exactly Policy.compute_loss from the notebook:
#            loss = -(logp * normalized_return).mean()
# Plus the KL penalty from the RLHF slide so the model does not drift into nonsense.
import re

import torch

from helper_lib.llm import PROMPT_TEMPLATE

START_PHRASE = "That is a great question"
END_PHRASE = "let me know if you have any other questions"


def _words(text):
    return re.findall(r"[a-z']+", text.lower())


def format_reward(response):
    """Shaped reward (like shaped_reward in the Module 11 notebook). Max = 5.0"""
    words = _words(response)
    start, end = _words(START_PHRASE), _words(END_PHRASE)

    # 1) position-by-position match of the first 5 words / last 9 words (0 .. 1 each)
    start_pos = sum(1 for i, w in enumerate(start) if i < len(words) and words[i] == w) / len(start)
    tail = words[-len(end):]
    tail = [""] * (len(end) - len(tail)) + tail
    end_pos = sum(1 for a, b in zip(tail, end) if a == b) / len(end)

    # 2) soft "the right words are near the right place" credit (0 .. 0.5 each) - gives a
    #    learning signal long before the exact phrase ever appears
    head_words, tail_words = set(words[:8]), set(words[-12:])
    start_soft = 0.5 * sum(w in head_words for w in set(start)) / len(set(start))
    end_soft = 0.5 * sum(w in tail_words for w in set(end)) / len(set(end))

    # 3) bonus for the exact phrase
    starts_ok = words[:len(start)] == start
    ends_ok = words[-len(end):] == end
    bonus = 1.0 * starts_ok + 1.0 * ends_ok

    return start_pos + end_pos + start_soft + end_soft + bonus, starts_ok, ends_ok


def _response_logp(model, sequences, prompt_len, pad_id):
    """Log-probability of every generated token, plus a mask of the real (non-padding) ones."""
    attention_mask = torch.ones_like(sequences)
    logits = model(input_ids=sequences, attention_mask=attention_mask).logits
    logp_all = torch.log_softmax(logits[:, :-1].float(), dim=-1)            # position t predicts token t+1
    token_logp = logp_all.gather(2, sequences[:, 1:].unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp[:, prompt_len - 1:]                              # keep only the answer part

    response = sequences[:, prompt_len:]
    # keep tokens up to and including the first <|endoftext|>; everything after it is padding
    is_eos = (response == pad_id).int()
    after_first_eos = (torch.cumsum(is_eos, dim=1) - is_eos) > 0
    mask = (~after_first_eos).float()
    return token_logp, mask


def rl_train_step(policy_model, ref_model, tokenizer, optimizer, question, device="cpu",
                  samples=8, max_new_tokens=48, kl_coef=0.02):
    """One policy-gradient update on one question (= train_one_epoch in the Module 11 Policy class)."""
    prompt = PROMPT_TEMPLATE.format(question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    # 1. run `samples` episodes: let the current policy answer the same question several times
    policy_model.eval()
    with torch.no_grad():
        sequences = policy_model.generate(**inputs, do_sample=True, top_k=50, temperature=1.0,
                                          max_new_tokens=max_new_tokens, num_return_sequences=samples,
                                          pad_token_id=tokenizer.eos_token_id)
    responses = tokenizer.batch_decode(sequences[:, prompt_len:], skip_special_tokens=True)

    # 2. reward each episode with our rule
    scored = [format_reward(r) for r in responses]
    rewards = torch.tensor([s[0] for s in scored], dtype=torch.float32, device=device)

    # 3. log-probabilities of the actions (tokens) that were taken - these need gradients
    policy_model.train()
    token_logp, mask = _response_logp(policy_model, sequences, prompt_len, tokenizer.eos_token_id)

    # 4. KL penalty vs. the frozen SFT model (RLHF slide): stay close to the original language
    with torch.no_grad():
        ref_logp, _ = _response_logp(ref_model, sequences, prompt_len, tokenizer.eos_token_id)
        kl = ((token_logp.detach() - ref_logp) * mask).sum(dim=1)
    returns = rewards - kl_coef * kl

    # 5. Module 11 compute_loss: normalize the returns, every token of an episode gets its return
    weights = returns
    if len(weights) > 1:
        weights = (weights - weights.mean()) / (weights.std(unbiased=False) + 1e-8)
    weights = weights.unsqueeze(1).expand_as(token_logp)
    loss = -(token_logp * weights * mask).sum() / mask.sum()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
    optimizer.step()

    success = sum(1 for _, s, e in scored if s and e) / samples
    return {
        "loss": loss.item(),
        "reward": rewards.mean().item(),
        "kl": kl.mean().item(),
        "success": success,
        "example": responses[int(rewards.argmax())],
    }
