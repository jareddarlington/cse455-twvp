"""Render SFT rows through Qwen3.5-4B's chat template and check the thinking block survives intact.

  python scripts/check_template.py datasets/objects365/train.jsonl datasets/objects365/test.jsonl [--n 200]
"""
import argparse
import json
import sys

sys.path.insert(0, __import__("os").path.dirname(__file__))
from export_hf import convert_messages  # noqa: E402  (HF-export message shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("test")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    tmpl = lambda m, **kw: proc.apply_chat_template(m, tokenize=False, **kw)

    rows = [json.loads(l) for _, l in zip(range(a.n), open(a.train))]
    for r in rows:
        tgt = r["messages"][1]["content"]
        for msgs in (r["messages"], convert_messages(r["messages"])):
            s = tmpl(msgs)
            assert s.count("<think>") == 1 and s.count("</think>") == 1, (r["id"], s[-400:])
            assert s.count("<|image_pad|>") == 1, r["id"]
            assert ("<|im_start|>assistant\n" + tgt + "<|im_end|>") in s, (r["id"], s[-400:])
    r = json.loads(open(a.test).readline())
    g = tmpl(r["messages"], add_generation_prompt=True)
    assert g.endswith("<|im_start|>assistant\n<think>\n"), repr(g[-80:])
    tok = proc.tokenizer(tmpl(rows[0]["messages"]))["input_ids"]
    print(f"template OK on {len(rows)} train rows (JSONL + HF shape); generation prompt opens <think>; "
          f"row 0 = {len(tok)} text tokens before image expansion")
    print(tmpl(rows[0]["messages"])[-700:])


if __name__ == "__main__":
    main()
