from helper_lib.rl import format_reward

good = "That is a great question. Paris is the capital of France. Let me know if you have any other questions."
half = "That is a great question. Paris is the capital of France."
bad = "Paris is the capital of France."
for text in [good, half, bad]:
    reward, starts_ok, ends_ok = format_reward(text)
    print(f"reward={reward:.2f} start_ok={starts_ok} end_ok={ends_ok} | {text[:40]}...")
# expect: 5.50 True True / 2.50 True False / 0.30 False False
