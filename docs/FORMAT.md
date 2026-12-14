# Shared SFT sample format (Objects365 + Pixmo-Points)

Use `twvp/format.py` to write and parse these so every dataset matches exactly.

## Visual primitives (inside `<think>`)
- Boxes: `<ref>chairs</ref><box>[[x1,y1,x2,y2],[x1,y1,x2,y2]]</box>`
- Points: `<point>[[x,y],[x,y]]</point>` (no `<ref>`, as in the paper)
- Integers in **[0, 999]**, normalized by image size: `round(x / W * 999)`. `norm_box`, `norm_point`.
- No spaces inside the list (`coords_str`). Boxes sorted left→right (x1, then y1); points by (x, y).
- `[x1,y1]` top-left, `[x2,y2]` bottom-right.

The paper uses special tokens `<|ref|> <|box|> <|point|>`; we use plain-text tags to avoid resizing
the vocabulary. Qwen3.5's own grounding also uses 0–1000-relative coordinates, so the scale is close
to what the base model already knows.

## Assistant turn
```
<think>
1. **...** intent analysis
2. **...** grounding with <ref>…</ref><box>[[…]]</box> or <point>[[…]]</point>
3. **...** tally / conclusion
</think>

CONCISE FINAL RESPONSE
```
- As in the paper: thinking content, then a **concise final response** (no `\boxed{}`), e.g.
  `There are 7 chairs in the image.` / `I count 1 chair.` / `There are no chairs in the image.`
  (`count_response(n, singular, plural, key)` picks one of three phrasings per sample).
- `</think>` is followed by a blank line: `assistant_text(thinking, final)` is byte-identical to how
  Qwen3.5's chat template renders an assistant turn with reasoning (checked by `scripts/check_template.py`),
  and Qwen3.5's generation prompt already opens `<think>\n`.
- Eval: `parse_count` (accepts `\boxed{N}`, digits or number words in the final response, "no …" = 0),
  `parse_boxes` / `parse_points`.

## Questions
Plain user questions, no "think step by step" — thinking is the default mode, as in the paper, so the
model must not learn to reason only when a trigger phrase is present. Objects365 uses 12 templates
(`twvp/o365/prompts.py`), e.g. "How many chairs can you see?", "Count the chairs in this image." 

## JSONL row
```json
{
  "id": "o365_train_123456_45", "source": "objects365", "task": "count", "split": "train",
  "image": "/gscratch/scrubbed/jaredwd/cse455-twvp/data/objects365/images/train/.../x.jpg",
  "width": 1024, "height": 768,
  "category": "chairs", "answer": 7, "gt_boxes": [[...], ...],
  "messages": [
    {"role": "user", "content": [{"type": "image", "image": "<same path>"},
                                 {"type": "text", "text": "How many chairs are in this image?"}]},
    {"role": "assistant", "content": "<think>\n...\n</think>\n\nThere are 7 chairs in the image."}
  ]
}
```
- `messages` uses the content-list form Qwen processors / TRL expect.
- Eval splits (`dev`, `test`) have only the user message; score against `answer` (+ `gt_boxes`).
- Pixmo-Points rows: same keys, `gt_points` instead of `gt_boxes`.

## Metrics
- Counting: exact match, off-by-one, on `parse_count(output)`.
- Grounding quality: box F1 @ IoU 0.5 (`box_f1`) between boxes in `<think>` and `gt_boxes`.
