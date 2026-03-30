import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoModelForCausalLM, AutoTokenizer
print("Loading tokenizer and model...")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2-1.5B-Instruct")
print("Tokenizer loaded")
lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-1.5B-Instruct")
print("Model loaded")
prompt = "<|im_start|>system\nYou decide Go moves.<|im_end|>\n<|im_start|>user\nBoard: empty. Policy top move: Q16 (0.9)\nNext move?<|im_end|>\n<|im_start|>assistant\nNext position: "
print("Prompt: ", prompt)
ids = tok(prompt, return_tensors="pt").input_ids
print("Input IDs: ", ids)
print(ids)
out = lm.generate(ids, max_new_tokens=5, do_sample=False)
print("Output: ", out)
print("Decoded output: ", tok.decode(out[0][ids.shape[1]:]))