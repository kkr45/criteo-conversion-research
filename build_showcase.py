#!/usr/bin/env python3
"""Build the KA2 Research Showcase deck (Option 1: narrated PowerPoint, 5 slides).
Speaker notes carry the full ~5-minute narration script (~700 words).
The presenter must record narration + camera in PowerPoint (Record Slide Show)
and verify playback in Slide Show mode before submitting.
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG_CI = OUT / "fig4_ap_ci.png"

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
TITLE_COLOR = RGBColor(0x1F, 0x3A, 0x5F)
BODY_COLOR = RGBColor(0x22, 0x22, 0x22)

def add_slide(title, bullets, notes, image=None):
    slide = prs.slides.add_slide(BLANK)
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9))
    tf = tx.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = title
    r.font.size = Pt(32); r.font.bold = True; r.font.color.rgb = TITLE_COLOR
    if image:
        slide.shapes.add_picture(str(image), Inches(0.6), Inches(1.5), width=Inches(7.2), height=Inches(5.1))
        tx = slide.shapes.add_textbox(Inches(8.2), Inches(1.5), Inches(4.5), Inches(5.1))
    else:
        tx = slide.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(12.1), Inches(5.1))
    tf = tx.text_frame; tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(14); p.level = 0
        r = p.add_run(); r.text = "•  " + b
        r.font.size = Pt(22); r.font.color.rgb = BODY_COLOR
    foot = slide.shapes.add_textbox(Inches(0.6), Inches(7.0), Inches(12.1), Inches(0.4))
    tf = foot.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run()
    r.text = "Kranthi Vanga  •  ANLY 530 — KA2 Final Research Paper  •  Leakage-Aware Purchase Conversion Prediction in Sponsored Search"
    r.font.size = Pt(12); r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    slide.notes_slide.placeholders[1].text = notes
    return slide

S1_NOTES = (
    "Sponsored search advertisers spend money on the basis of a prediction: will this click become a purchase? "
    "That prediction has to be made with only the information available when the click happens. "
    "The problem is that retrospective logs mix click-time information with things that are only known after the purchase. "
    "A model trained on that mixture can look almost perfect offline, with average precision above 0.95, and still be unusable in production. That matters because budgets, bids, and traffic decisions are all made on those scores. If the score is an artefact, the money follows the artefact. "
    "My research asks a simple question: once every field is checked against the time it could have been known, what can a conversion model honestly establish?"
)
S2_NOTES = (
    "I used the Criteo Sponsored Search Conversion Log: almost 16 million clicks from August to November 2020. "
    "I drew two independent 500,000-click samples, split each one chronologically, 60-20-20, so the test set is always later in time than the training set. "
    "I compared five logistic arms and gradient boosting on the same splits, and I audited every field for availability at click time — "
    "checking sentinel patterns, single-feature performance, and drop-one ablations. "
    "Average precision is my primary metric, because only about 10 percent of clicks convert, and a model that looks good on ROC-AUC can still be poor where it matters. I also checked calibration, because a model used to allocate budget needs probabilities that mean what they say, not just a good ordering."
)
S3_NOTES = (
    "Here is the result. The contaminated baseline reaches average precision 0.955. "
    "Remove one field — product price — and it falls to 0.181. That is a drop of 0.77, and it is not a sampling artefact: "
    "the second sample gives 0.185, the 95 percent confidence interval is 0.176 to 0.187, and a redesigned 30-day embargo validation holds it at 0.169. "
    "Why? Price is exactly zero for every non-conversion and positive for 93 percent of conversions. Price alone scores 0.940. "
    "It encodes the outcome. Gradient boosting does not rescue it — the signal is in the feature set, not the algorithm. The conservative arm, which removes a different, timing-uncertain field instead, is indistinguishable from the baseline, so the problem was never that field. And the embargo test matters: even after a 30-day gap, so labels had time to mature, the contaminated baseline still scores 0.953, because the leak lives in the features, not in the split. "
    "But the corrected model is still useful: its top decile converts at 21.5 percent, against a 9.9 percent base rate."
)
S4_NOTES = (
    "What can and cannot be concluded? The corrected model is calibrated, stable across samples, weeks, and device groups, and worth about twice the base rate at the top of its ranking. "
    "It is a ranking and triage tool, not a purchase detector — at a validation-chosen threshold it finds about half of all conversions while flagging 30 percent of clicks. "
    "Limitations: the timing of one field, clicks in the past week, remains uncertain — its sentinel rate shows no extreme label dependence, but that is consistent with, not proof of, click-time availability. The hashed categories cannot be interpreted substantively; "
    "and these numbers describe the 2020 Criteo log, not any other period. Above all, predictive performance does not establish causality."
)
S5_NOTES = (
    "My contribution is a systematic feature-availability audit for data whose generating process is not fully documented. "
    "It has six stages: map each field to the decision point, test sentinel rates by outcome, run single-feature diagnostics, "
    "do drop-one ablations, check under temporal and embargo validation, and record the verdict per field — failing closed, so an undocumented field is treated as unavailable. "
    "Next steps are to apply the audit at data ingestion, test grouped splitting by user and product, and validate on a later time period before any deployment claim. The full manuscript, code, and reproduction instructions are in the repository linked on this slide. "
    "Thank you — I welcome your questions."
)

add_slide("Why a 0.95 model can be useless",
          ["Advertisers bid on post-click purchase probability — decided at click time",
           "Retrospective logs mix click-time fields with post-outcome fields",
           "A model can score AP > 0.95 offline and still be undeployable",
           "Research question: what survives a feature-availability audit?"],
          S1_NOTES)
add_slide("What I investigated — and how",
          ["Criteo Sponsored Search Conversion Log: 15,995,634 clicks, Aug–Nov 2020",
           "Two independent 500,000-click samples (seeds 530, 531); chronological 60/20/20 splits",
           "Arms A–E + gradient boosting on identical splits; primary metric: average precision",
           "Audit: sentinel rates, single-feature AP, drop-one ablations, bootstrap CIs (2,000 resamples)"],
          S2_NOTES)
add_slide("The cliff: 0.955 → 0.181",
          ["Removing product_price alone costs 0.774 AP",
           "Second sample: 0.185  •  95% CI [0.176, 0.187]  •  30-day embargo: 0.169",
           "Price alone: AP 0.940 — 0.0 for every non-conversion",
           "Corrected model still useful: top decile converts at 21.5% vs 9.9% base rate"],
          S3_NOTES, image=FIG_CI)
add_slide("What can — and cannot — be concluded",
          ["Corrected model: calibrated (ECE 0.009), stable across samples, weeks, subgroups",
           "Ranking / triage tool, not a purchase detector: recall 0.54 at the operating threshold",
           "Limitations: nb_clicks_1week timing uncertain; hashed categories uninterpretable; 2020 log only",
           "Performance ≠ causality"],
          S4_NOTES)
add_slide("Contribution and next steps",
          ["A 6-stage feature-availability audit for undocumented data — failing closed",
           "Apply the audit at ingestion, before model selection",
           "Next: grouped splitting by user/product; validation on a later period",
           "Repository: github.com/kkr45/criteo-conversion-research"],
          S5_NOTES)

out = HERE / "ANLY530_KA2_Research_Showcase.pptx"
prs.save(str(out))
words = sum(len(n.split()) for n in [S1_NOTES, S2_NOTES, S3_NOTES, S4_NOTES, S5_NOTES])
print(f"Saved {out} ({out.stat().st_size/1024:.0f} KB); slides={len(prs.slides)}; narration words={words} (~{words/140:.1f} min at 140 wpm)")
