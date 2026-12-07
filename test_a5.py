from helper_lib.rl import format_reward

good = "That is a great question. Paris is the capital of France. Let me know if you have any other questions."
half = "That is a great question. Paris is the capital of France."
bad = "Paris is the capital of France."
for text in [good, half, bad]:
    reward, starts_ok, ends_ok = format_reward(text)
    print(f"reward={reward:.2f} start_ok={starts_ok} end_ok={ends_ok} | {text[:40]}...")
# expect: 5.00 True True / about 2.6 True False / about 0.1 False False
