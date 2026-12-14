"""SFT Qwen3.5-4B on TwVP-format JSONL (docs/FORMAT.md) with the HF Trainer; logs to W&B.

  accelerate/torchrun ... -m twvp.train.sft --train datasets/objects365/train.jsonl [more.jsonl ...] \
      --output_dir RUN_DIR --run_name NAME [any transformers.TrainingArguments flag]

Loss is on the assistant turn only (`<think>…</think>\n\n<answer><|im_end|>`). A slice of the training
rows, held out by image, gives eval_loss. Count accuracy is measured afterwards on dev/test.
"""
import json
import os
import random
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, HfArgumentParser, Trainer, TrainingArguments
import transformers.trainer as _hf_trainer

# The repo's datasets/ folder (our JSONL) is importable as a namespace package from the repo root, so
# transformers thinks Hugging Face `datasets` is installed and crashes on `datasets.Dataset`. We pass
# plain lists, so tell the Trainer the library is absent.
_hf_trainer.is_datasets_available = lambda: False


@dataclass
class ScriptArgs:
    train: list[str] = field(default_factory=lambda: ["datasets/objects365/train.jsonl"])
    model: str = field(default_factory=lambda: os.environ.get("TWVP_BASE_MODEL") or "Qwen/Qwen3.5-4B")
    eval_frac: float = 0.02          # held out by image
    max_train: int = 0               # 0 = all (smoke tests use a few hundred)
    max_pixels: int = 1024 * 1024    # cap image tokens (~1k); Objects365 is ~640x512 -> ~330 tokens
    max_len: int = 4096              # drop longer samples rather than truncate the answer
    freeze_vision: bool = True       # train LLM + merger, keep the ViT fixed
    seed_split: int = 0


def load_rows(paths, eval_frac, seed, max_train):
    rows = [json.loads(l) for p in paths for l in open(p)]
    rows = [r for r in rows if any(m["role"] == "assistant" for m in r["messages"])]
    imgs = sorted({r["image"] for r in rows})
    random.Random(seed).shuffle(imgs)
    held = set(imgs[: int(len(imgs) * eval_frac)])
    train = [r for r in rows if r["image"] not in held]
    ev = [r for r in rows if r["image"] in held]
    random.Random(seed).shuffle(train)
    if max_train:
        train, ev = train[:max_train], ev[: max(8, max_train // 20)]
    return train, ev


class Collator:
    def __init__(self, processor, max_len):
        self.p, self.max_len = processor, max_len
        tok = processor.tokenizer
        self.prefix = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.im_end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id

    def __call__(self, rows):
        convs = [r["messages"] for r in rows]
        b = self.p.apply_chat_template(convs, tokenize=True, return_dict=True, return_tensors="pt",
                                       add_generation_prompt=False, processor_kwargs={"padding": True})
        ids = b["input_ids"]
        labels = torch.full_like(ids, -100)
        k = len(self.prefix)
        for i, seq in enumerate(ids.tolist()):
            start = max(j + k for j in range(len(seq) - k + 1) if seq[j:j + k] == self.prefix)
            end = seq.index(self.im_end, start) + 1          # learn to stop
            labels[i, start:end] = ids[i, start:end]
        b["labels"] = labels
        b.pop("token_type_ids", None)
        b["use_cache"] = False   # a KV cache + activation-checkpoint recompute doubles the keys
        return b


def main():
    sa, ta = HfArgumentParser((ScriptArgs, TrainingArguments)).parse_args_into_dataclasses()
    proc = AutoProcessor.from_pretrained(sa.model, max_pixels=sa.max_pixels)
    proc.tokenizer.padding_side = "right"
    train, ev = load_rows(sa.train, sa.eval_frac, sa.seed_split, sa.max_train)

    # Drop over-long samples (count text tokens + image tokens via the processor once).
    col = Collator(proc, sa.max_len)
    def ok(r):
        return col([r])["input_ids"].shape[1] <= sa.max_len
    if ta.process_index == 0:
        print(f"train {len(train)}  eval {len(ev)}  files {sa.train}", flush=True)
        ex = col(train[:1])
        n = int((ex["labels"] != -100).sum())
        print(f"example: {ex['input_ids'].shape[1]} tokens, {n} supervised:\n"
              + proc.tokenizer.decode(ex["input_ids"][0][ex["labels"][0] != -100]), flush=True)
    long_ = [r["id"] for r in train[:200] if not ok(r)]
    if long_:
        print(f"warning: {len(long_)}/200 sampled rows exceed max_len {sa.max_len}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(sa.model, dtype=torch.float32 if ta.fsdp else torch.bfloat16)
    if sa.freeze_vision:
        for n_, p in model.named_parameters():
            if ".visual." in n_ and ".merger." not in n_:
                p.requires_grad_(False)
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if ta.process_index == 0:
        print(f"trainable params {ntr / 1e9:.2f}B / {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B",
              flush=True)
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False

    ta.remove_unused_columns = False
    trainer = Trainer(model=model, args=ta, train_dataset=train, eval_dataset=ev or None, data_collator=col)
    trainer.train(resume_from_checkpoint=_last_ckpt(ta.output_dir))
    final = os.path.join(ta.output_dir, "final")
    trainer.save_model(final)
    if trainer.is_world_process_zero():
        proc.save_pretrained(final)
        to_bf16(final)


def to_bf16(d):
    """FSDP saves fp32 (~20 GB, mode 600). Rewrite as bf16, group/world-readable, for eval and sharing."""
    import glob
    from safetensors.torch import load_file, save_file
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in load_file(f).items()}
        save_file(sd, f + ".tmp", metadata={"format": "pt"})
        os.replace(f + ".tmp", f)
    cfg = os.path.join(d, "config.json")
    with open(cfg) as fh:
        txt = fh.read()
    with open(cfg, "w") as fh:
        fh.write(txt.replace('"dtype": "float32"', '"dtype": "bfloat16"'))
    for f in os.listdir(d):
        os.chmod(os.path.join(d, f), 0o664)
    print(f"saved bf16 model to {d}", flush=True)


def _last_ckpt(d):
    if not os.path.isdir(d):
        return None
    c = sorted((x for x in os.listdir(d) if x.startswith("checkpoint-")), key=lambda x: int(x.split("-")[1]))
    return os.path.join(d, c[-1]) if c else None


if __name__ == "__main__":
    main()
