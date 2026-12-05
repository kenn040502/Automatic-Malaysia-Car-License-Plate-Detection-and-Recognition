"""Small web tool to check / fix the plate text of every OCR crop.

    python training/label_tool.py        -> opens http://127.0.0.1:7870

Shows one crop at a time with the guessed text. Fix the text if needed and press Enter
(or "Save & next"). "Skip / unreadable" marks the crop to be excluded from training.
Progress is saved to data/ocr/labels.csv after every crop, so you can stop and resume any time.
Test-split crops are shown first: an honest test set matters most.
"""
import csv

import gradio as gr

from common import OCR_DIR
from alpr.plate_rules import check, clean

LABELS = OCR_DIR / "labels.csv"
FIELDS = ["file", "split", "text", "verified"]


def load():
    with open(LABELS, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(rows):
    tmp = LABELS.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(LABELS)


ROWS = load()
ORDER = sorted(range(len(ROWS)), key=lambda i: ({"test": 0, "val": 1, "train": 2}[ROWS[i]["split"]], i))


def next_todo(after=-1):
    for pos, i in enumerate(ORDER):
        if pos > after and ROWS[i]["verified"] == "0":
            return pos
    return None


def show(pos):
    done = sum(r["verified"] != "0" for r in ROWS)
    progress = f"**{done} / {len(ROWS)}** reviewed"
    if pos is None:
        return None, "", progress + " — all done 🎉", "", None
    r = ROWS[ORDER[pos]]
    res = check(r["text"])
    hint = f"{res.label} {res.describe()}" if r["text"] else ""
    return str(OCR_DIR / "crops" / r["file"]), r["text"], f"{progress} — `{r['file']}` ({r['split']})", hint, pos


def submit(text, pos):
    if pos is not None:
        ROWS[ORDER[pos]].update(text=clean(text), verified="1" if clean(text) else "skip")
        save(ROWS)
    return show(next_todo(pos if pos is not None else -1))


def skip(pos):
    if pos is not None:
        ROWS[ORDER[pos]].update(text="", verified="skip")
        save(ROWS)
    return show(next_todo(pos if pos is not None else -1))


with gr.Blocks(title="Plate label tool") as tool:
    gr.Markdown("## Plate text labelling\nType exactly what the plate shows (letters and digits, spaces are ignored).")
    state = gr.State()
    status = gr.Markdown()
    image = gr.Image(type="filepath", height=180, show_label=False)
    text = gr.Textbox(label="Plate text", autofocus=True)
    hint = gr.Markdown()
    with gr.Row():
        ok = gr.Button("Save & next (Enter)", variant="primary")
        bad = gr.Button("Skip / unreadable")
    outs = [image, text, status, hint, state]
    tool.load(lambda: show(next_todo()), None, outs)
    ok.click(submit, [text, state], outs)
    text.submit(submit, [text, state], outs)
    bad.click(skip, state, outs)

if __name__ == "__main__":
    tool.launch(server_name="127.0.0.1", server_port=7870, inbrowser=True)
