#!/usr/bin/env python3
"""Rebuild the KA2 Research Showcase deck in the styling of the example deck
Team1_Who_Does_the_Thinking_Now__1.pptx (dark navy / white alternating slides,
Cambria headlines, Calibri labels, orange #E05A2B / gold #E8A33D / teal #2F8F8A).
Content and speaker notes are carried over unchanged from the plain deck.
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OLD = HERE / "ANLY530_KA2_Research_Showcase.pptx"

NAVY = RGBColor(0x12, 0x18, 0x20)
CARD_DARK = RGBColor(0x1E, 0x28, 0x33)
QUOTE_DARK = RGBColor(0x24, 0x1A, 0x16)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_LIGHT = RGBColor(0xF1, 0xF4, 0xF8)
ORANGE = RGBColor(0xE0, 0x5A, 0x2B)
GOLD = RGBColor(0xE8, 0xA3, 0x3D)
TEAL = RGBColor(0x2F, 0x8F, 0x8A)
LIGHT = RGBColor(0xED, 0xF1, 0xF5)
MUTED_L = RGBColor(0x97, 0xA6, 0xB4)
MUTED_L2 = RGBColor(0x6E, 0x7C, 0x8A)
FOOT_L = RGBColor(0xB9, 0xC5, 0xD1)
DARK = RGBColor(0x17, 0x20, 0x2A)
MUTED_D = RGBColor(0x5C, 0x69, 0x75)
GREY_LINE = RGBColor(0xC3, 0xCD, 0xD6)

old = Presentation(str(OLD))
NOTES = [s.notes_slide.placeholders[1].text for s in old.slides]

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color

def tb(slide, x, y, w, h, text, font="Calibri", size=14, color=DARK, bold=False, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = text
    r.font.name = font; r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    r.font.color.rgb = color
    return box

def kicker_title(slide, kicker, kcolor, title, tcolor, title_size=32):
    tb(slide, 0.72, 0.24, 9.0, 0.28, kicker, "Calibri", 11.5, kcolor, bold=True)
    tb(slide, 0.70, 0.52, 12.0, 0.85, title, "Cambria", title_size, tcolor, bold=True)

def card(slide, x, y, w, h, fill):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    return sh

def footer(slide, text, color):
    tb(slide, 0.72, 6.98, 11.9, 0.30, text, "Calibri", 10, color)

def set_notes(slide, i):
    slide.notes_slide.placeholders[1].text = NOTES[i]

# ---- Slide 1: cover (dark) ----
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
for (x, y, d, fill, line) in [(8.10, 0.70, 4.10, NAVY, RGBColor(0x2C,0x39,0x45)),
                              (8.77, 1.37, 2.76, NAVY, RGBColor(0x3A,0x48,0x56)),
                              (9.43, 2.03, 1.44, RGBColor(0x3A,0x22,0x19), ORANGE)]:
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line: sh.line.color.rgb = line; sh.line.width = Pt(1.5)
    else: sh.line.fill.background()
tb(s, 9.45, 0.89, 1.40, 0.26, "LEAKAGE", "Calibri", 10.5, MUTED_L2, bold=True)
tb(s, 9.45, 1.55, 1.40, 0.26, "AUDIT", "Calibri", 10.5, RGBColor(0x8B,0x9A,0xA8), bold=True)
tb(s, 9.45, 2.62, 1.40, 0.26, "VALUE", "Calibri", 10.5, ORANGE, bold=True)
tb(s, 0.90, 0.95, 4.00, 0.35, "ANLY 530  •  KA2 FINAL", "Calibri", 13, ORANGE, bold=True)
tb(s, 0.85, 1.30, 7.6, 2.0, "Leakage-Aware Purchase\nConversion Prediction", "Cambria", 36, LIGHT, bold=True)
tb(s, 0.90, 3.70, 6.40, 0.45, "What survives when the leak is removed?", "Calibri", 20, GOLD)
tb(s, 0.90, 4.35, 6.00, 0.90, "A 0.955 average-precision model falls to 0.181 once a single\noutcome-derived field is removed — and the corrected model\nstill earns its keep.", "Calibri", 14.5, MUTED_L)
sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.90), Inches(5.45), Inches(1.40), Pt(2))
sh.fill.solid(); sh.fill.fore_color.rgb = ORANGE; sh.line.fill.background()
tb(s, 0.90, 5.65, 4.00, 0.28, "PRESENTED BY", "Calibri", 10.5, MUTED_L2, bold=True)
tb(s, 0.90, 5.98, 11.50, 0.70, "Kranthi Vanga  •  ANLY 530  •  1 December 2026", "Calibri", 13, FOOT_L)
set_notes(s, 0)

# ---- Slide 2: the problem (dark, 3 stat cards + quote) ----
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
kicker_title(s, "THE PROBLEM", GOLD, "A 0.95 model can be useless", LIGHT)
stats = [("0.955", ORANGE, "contaminated baseline AP —\ncarried by product_price"),
         ("0.181", GOLD, "defensible model AP —\nthe honest number"),
         ("0.774", TEAL, "price effect (B − D) —\nfour fifths of the score")]
for i, (num, col, cap) in enumerate(stats):
    x = 0.72 + i * 4.08
    card(s, x, 2.05, 3.73, 2.00, CARD_DARK)
    tb(s, x + 0.32, 2.25, 3.20, 0.80, num, "Cambria", 40, col, bold=True)
    tb(s, x + 0.32, 3.10, 3.15, 0.80, cap, "Calibri", 13.5, MUTED_L)
card(s, 0.72, 4.42, 11.89, 1.95, QUOTE_DARK)
tb(s, 1.00, 4.45, 0.90, 1.20, "“", "Cambria", 88, ORANGE, bold=True)
tb(s, 1.95, 4.62, 10.30, 1.00, "Removing one field — product_price — costs 0.774 average precision.\nThe question is not which algorithm wins, but what the data can honestly establish.", "Cambria", 19, LIGHT)
tb(s, 1.95, 5.75, 10.30, 0.40, "Criteo Sponsored Search Conversion Log, 15,995,634 clicks, Aug–Nov 2020", "Calibri", 13, RGBColor(0xC3,0xAF,0xA6))
footer(s, "Kranthi Vanga  •  ANLY 530 — KA2 Final  •  1 / 5", MUTED_L2)
set_notes(s, 1)

# ---- Slide 3: the evidence (light, figure + numbered points) ----
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
kicker_title(s, "THE EVIDENCE", TEAL, "The cliff: 0.955 → 0.181", DARK)
s.shapes.add_picture(str(OUT / "fig4_ap_ci.png"), Inches(0.72), Inches(1.55), width=Inches(7.0), height=Inches(4.9))
points = [("01", ORANGE, "SECOND SAMPLE", "D is 0.185 on a fresh 500k sample —\nthe cliff reproduces."),
          ("02", GOLD, "UNCERTAINTY", "95% CI [0.176, 0.187];\n30-day embargo holds D at 0.169."),
          ("03", TEAL, "STILL USEFUL", "Top decile converts at 21.5%\nvs a 9.9% base rate (lift 2.17).")]
for i, (num, col, head, body) in enumerate(points):
    x = 8.05
    y = 1.55 + i * 1.65
    card(s, x, y, 4.55, 1.45, CARD_LIGHT)
    tb(s, x + 0.30, y + 0.15, 1.0, 0.60, num, "Cambria", 32, col, bold=True)
    tb(s, x + 1.30, y + 0.18, 3.0, 0.30, head, "Calibri", 12, DARK, bold=True)
    tb(s, x + 1.30, y + 0.55, 3.0, 0.80, body, "Calibri", 13, MUTED_D)
footer(s, "Test AP with 95% bootstrap CIs (2,000 resamples)  •  Kranthi Vanga  •  3 / 5", MUTED_L2)
set_notes(s, 2)

# ---- Slide 4: interpretation (dark, 3 cards + quote) ----
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
kicker_title(s, "WHAT IT MEANS", GOLD, "Calibrated, stable — and modest", LIGHT)
cards = [("CALIBRATED", ORANGE, "D-logistic ECE 0.009,\nslope 0.878 — probabilities\nmean what they say."),
         ("STABLE", GOLD, "Second sample, rolling\nwindows, subgroups, and\na 30-day embargo agree."),
         ("A TRIAGE TOOL", TEAL, "Recall 0.54 at the operating\nthreshold — finds half the\nconversions, flags 30% of clicks.")]
for i, (head, col, body) in enumerate(cards):
    x = 0.72 + i * 4.08
    card(s, x, 2.05, 3.73, 2.60, CARD_DARK)
    tb(s, x + 0.32, 2.30, 3.10, 0.35, head, "Calibri", 13, col, bold=True)
    tb(s, x + 0.32, 2.80, 3.10, 1.60, body, "Calibri", 15, LIGHT)
card(s, 0.72, 4.95, 11.89, 1.60, QUOTE_DARK)
tb(s, 1.05, 5.15, 11.30, 0.40, "The limit to state plainly:  nb_clicks_1week timing is still uncertain, and performance is not causality.", "Cambria", 20, LIGHT)
tb(s, 1.05, 6.05, 11.30, 0.35, "These numbers describe the 2020 Criteo log — re-validate before any deployment claim.", "Calibri", 12, MUTED_L)
footer(s, "Kranthi Vanga  •  ANLY 530 — KA2 Final  •  4 / 5", MUTED_L2)
set_notes(s, 3)

# ---- Slide 5: contribution (light, numbered cards) ----
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
kicker_title(s, "CONTRIBUTION", TEAL, "An audit that fails closed", DARK)
cards = [("01", ORANGE, "MAP", "Every field against the\ndecision point — the click."),
         ("02", GOLD, "TEST", "Sentinel rates, single-feature\nAP, drop-one ablations."),
         ("03", TEAL, "SIGN OFF", "Undocumented fields are\ntreated as unavailable.")]
for i, (num, col, head, body) in enumerate(cards):
    x = 0.72 + i * 4.08
    card(s, x, 1.65, 3.73, 3.35, CARD_LIGHT)
    tb(s, x + 0.35, 1.90, 1.50, 0.75, num, "Cambria", 40, col, bold=True)
    tb(s, x + 0.35, 2.75, 3.10, 0.30, head, "Calibri", 12, DARK, bold=True)
    tb(s, x + 0.35, 3.12, 3.10, 1.10, body, "Calibri", 15, DARK)
    tb(s, x + 0.35, 4.42, 3.10, 0.40, "Six stages, in the paper §5", "Calibri", 11, MUTED_D)
card(s, 0.72, 5.35, 11.89, 1.05, WHITE)
tb(s, 1.05, 5.52, 11.30, 0.40, "Next: apply the audit at ingestion, test grouped splitting, validate on a later period.", "Calibri", 15, DARK)
tb(s, 1.05, 5.95, 11.30, 0.35, "Repository: github.com/kkr45/criteo-conversion-research  •  Thank you — I welcome your questions.", "Calibri", 12, MUTED_D)
footer(s, "Kranthi Vanga  •  ANLY 530 — KA2 Final  •  5 / 5", MUTED_L2)
set_notes(s, 4)

out = HERE / "ANLY530_KA2_Research_Showcase.pptx"
prs.save(str(out))
words = sum(len(n.split()) for n in NOTES)
print(f"Saved {out} ({out.stat().st_size/1024:.0f} KB); slides={len(prs.slides)}; narration words={words} (~{words/140:.1f} min at 140 wpm)")
