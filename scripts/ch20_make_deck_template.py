"""Chapter 20 -- turn Tomas's Chapter 18 deck into a template.

Each number that changes when the data are refreshed is replaced by a
placeholder in braces, inside the run that held it, so the run keeps its
font, size and color. Code Example 20.9 fills the placeholders.
Run from the repository root:  python scripts/ch20_make_deck_template.py
Reads  data/ch18_tomas_deck.pptx
Writes data/ch20_deck_template.pptx
"""
from pptx import Presentation

EDITS = {
    1: [("February 2026", "{month}")],
    2: [("by 64% over", "by {saving_pct} over"), ("64%", "{saving_pct}"),
        ("1.1 M", "{saving_mxn} M"), ("4.1%", "{miss_pct}"),
        ("against 11.8% today", "against {naive_pct} today")],
    3: [("missed by 12% a week and cost 1.7 million",
         "missed by {naive_pct_round} a week and cost {naive_mxn} million")],
    6: [("misses by 4.1% a week", "misses by {miss_pct} a week")],
}
FOOT = "51 weeks to 16 Feb 2026"

deck = Presentation("data/ch18_tomas_deck.pptx")
for number, slide in enumerate(deck.slides, start=1):
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for para in shape.text_frame.paragraphs:
            for run in para.runs:
                text = run.text
                if FOOT in text:
                    text = text.replace(FOOT, "51 weeks to {through}")
                for old, new in EDITS.get(number, []):
                    if text == old or (len(old) > 6 and old in text):
                        text = text.replace(old, new)
                run.text = text
deck.save("data/ch20_deck_template.pptx")

check = Presentation("data/ch20_deck_template.pptx")
for number, slide in enumerate(check.slides, start=1):
    for shape in slide.shapes:
        if shape.has_text_frame and "{" in shape.text_frame.text:
            print(number, shape.name, "|", shape.text_frame.text.replace("\n", " / "))
