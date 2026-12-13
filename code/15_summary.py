"""Step 15: end_to_end_summary.pdf - dataset, executive summary, all student decisions, date/time, file path.
Usage: python 15_summary.py <pdf_path>"""
import sys
from datetime import datetime
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

pdf_path = Path(sys.argv[1]).resolve()
now = datetime.now().astimezone()
NAVY, INK, INK2, GRID = "#0d366b", "#0b0b0b", "#52514e", "#e4e3df"
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.HexColor(NAVY))
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=colors.HexColor(NAVY),
                    spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor(INK), spaceAfter=4)
CELL = ParagraphStyle("c", parent=BODY, fontSize=8.6, leading=10.8, spaceAfter=0)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
META = ParagraphStyle("m", parent=BODY, fontSize=8.5, textColor=colors.HexColor(INK2))
P = Paragraph


def table(rows, widths):
    t = Table([[P(str(c), CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)],
              colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3fa")),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(NAVY))]))
    return t


decisions = [
    ["#", "Decision", "My choice", "Note"],
    ["1", "How will the business use the predictions?", "A. Targeted outreach before arrival",
     "First chose D (find causes). Changed after learning that prediction shows patterns, not causes."],
    ["2", "Which columns to remove for leakage?", "C. Outcome + check-in columns",
     "Removed reservation_status, reservation_status_date, assigned_room_type, booking_changes. First chose B; "
     "changed after a test showed assigned_room_type leaks check-in facts."],
    ["3", "What to do with duplicate rows?", "C. Keep all rows, keep twins together",
     "28.5% of rows were extra copies, mostly group bookings."],
    ["4", "How to split training and test data?", "B. Time split at 1 April 2017",
     "Train: Jul 2015-Mar 2017 (91,378 rows). Test: Apr-Aug 2017 (27,830 rows)."],
    ["5", "Which performance measure picks the best model?", "D. F1 score", "Balances precision and recall."],
    ["6", "What alert threshold to use?", "B. Best F1: 22%",
     "Recall 85%, precision 69%, about 92 new flags per day."],
    ["7", "When to contact flagged guests?", "D. Two contacts",
     "Day after booking and 30 days before arrival. 72% of correct alerts are still open at contact 1."],
    ["8", "How to prove the outreach works?", "C. Randomized test",
     "3 months, 50% outreach / 50% control, about 4,140 bookings per group."],
    ["9", "What result triggers full rollout?", "C. Break-even plus a margin",
     "Roll out if save rate is 4% or more; review at 2.1-4%; stop below 2.1%."],
    ["10", "Format of the communication artifact?", "B. Decision report (PDF)", "6 pages, for a fictitious Revenue Director."],
    ["11", "How to organize the report?", "C. Answer first, evidence heavy",
     "Decision request on page 1; two pages of model evidence."],
    ["12", "Visual design of the report?", "C. Table-led", "Mostly tables, three charts."],
]
analyst = [
    ["Topic", "Decision made by the analyst (one sensible outcome)"],
    ["Target", "is_canceled (1 = canceled, 0 = not canceled)"],
    ["Cleaning", "Removed 180 zero-guest bookings and 2 price errors; filled missing children (0), country "
                 "('Unknown'), agent ('none'); company replaced by has_company; arrival year removed"],
    ["Model setup", "Time-based 20% holdout inside training for model selection; no class rebalancing; "
                    "10-minute FLAML search over LightGBM, XGBoost, CatBoost, random forest, extra trees, "
                    "logistic regression"],
    ["Business assumptions", "Imaginary: EUR 5 per contact; 15% planning save rate; booking value = price x nights"],
]

story = [
    P("End-to-End Classification Project: Summary", H1),
    P("BAN 615 Predictive Business Analytics, Quinnipiac University School of Business  |  Student: Jamie Panek", META),
    P(f"Created: {now:%A, %d %B %Y, %H:%M} ({now.tzname()})", META),
    P(f"File path: {pdf_path}", META),
    P("Dataset", H2),
    P("Hotel Booking Demand (Antonio, Almeida and Nunes, 2019), from Kaggle: "
      "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand. It holds 119,390 bookings and 32 columns "
      "for two hotels in Portugal: a city hotel and a resort hotel. Arrivals run from July 2015 to August 2017. "
      "Each row is one booking. The target, is_canceled, shows whether the booking was canceled. 37% of bookings "
      "were canceled."),
    P("Executive summary", H2),
    P("We built a model that predicts, on the day of booking, which guests are likely to cancel. The goal is to "
      "support a fictitious business decision: should the hotels contact high-risk guests to keep their bookings? "
      "We removed facts that are known only after booking. We tested the model on future months (April-August 2017) "
      "that it never saw. AutoML (FLAML) compared six model types. LightGBM, a set of 9 small boosted decision trees, "
      "had the best F1 score: 0.703 on validation and 0.712 on the test set (ROC AUC 0.888)."),
    P("At a 22% alert threshold, the model catches 85% of cancelers, and 69% of its alerts are real. With contacts "
      "the day after booking and 30 days before arrival, the hotels would make about 124 contacts per day. Under "
      "imaginary assumptions (EUR 5 per contact, 15% save rate), expected net benefit is about EUR 580k per 5 months. "
      "Outreach breaks even at a save rate of 2.1%. Because the save rate is unknown, we recommend a 3-month "
      "randomized pilot, with full rollout only if the measured save rate is 4% or more. The model shows patterns, "
      "not causes, so it should not be used to set policies such as deposit rules."),
    P("Key decisions I made", H2),
    table(decisions, [0.3, 2.0, 1.75, 2.95]),
    P("Decisions made for me by the analyst", H2),
    table(analyst, [1.4, 5.6]),
    P("Deliverables", H2),
    P(f"Decision report: {pdf_path.parent / 'Cancellation_Outreach_Decision_Report.pdf'}<br/>"
      f"Analysis code: {pdf_path.parent.parent / 'code'}", BODY),
]
doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.7 * inch, title="End-to-End Summary", author="Jamie Panek")
doc.build(story)
print("written", pdf_path, now.isoformat(timespec="minutes"))
