# Training settings (must match exactly)

- Base model: Qwen3.5-4B (`Qwen/Qwen3.5-4B`), thinking on
- Method: full fine-tune (no LoRA)
- Trained: LLM + vision-language merger
- Frozen: vision encoder (ViT)
- Loss: assistant turn only, including `<|im_end|>`
- Data format: `docs/FORMAT.md`
- Optimizer: AdamW, β1 0.9, β2 0.999, ε 1e-8
- Learning rate: 1e-5
- LR schedule: cosine
- Warmup: 3% of steps (`--warmup_steps 0.03`)
- Weight decay: 0
- Grad clip: 1.0
- Global batch: 64 samples per optimizer step
- Epochs: 2
- Precision: bf16
- Image cap: `max_pixels = 1048576` (1024×1024)
- Max sequence length: 4096 tokens (longer samples dropped, not truncated)
- Held-out for eval_loss: 2%, split by image
- Seed: 0

# Eval settings (must match exactly)

- Script: `twvp/eval/count.py` (vLLM)
- Decoding: greedy, temperature 0
- Thinking: on
- Max new tokens: 6144
- Image cap: `max_pixels = 1048576`
- Answer parser: `twvp.format.parse_count`
- No `</think>` in output = wrong
