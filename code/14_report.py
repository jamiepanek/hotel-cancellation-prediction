"""Step 14: build the decision report PDF for the (fictitious) Revenue Director.
Design: answer first, evidence heavy (Decision 11 = C), table-led with three charts (Decision 12 = C).
Usage: python 14_report.py <outputs_dir> <pdf_path>"""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

out, pdf_path = Path(sys.argv[1]), Path(sys.argv[2])
figs = out / "figs"
figs.mkdir(exist_ok=True)
bc = json.loads((out / "business_case.json").read_text())
am = json.loads((out / "automl_results.json").read_text())
comp = pd.read_csv(out / "model_comparison.csv")
thr = pd.read_csv(out / "threshold_table.csv")
imp = pd.read_csv(out / "feature_importance.csv", index_col=0)["gain_pct"]
A, CITY, RES = bc["All"], bc["City Hotel"], bc["Resort Hotel"]
COST = A["contact_cost"]
SLOPE = A["expected_saved_revenue"] / bc["assumptions"]["save_rate"]   # saved revenue per 1.0 of save rate
BREAK_EVEN = COST / SLOPE
r22 = thr.loc[(thr["threshold"] - 0.22).abs().idxmin()]

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, NAVY = "#2a78d6", "#eb6834", "#0d366b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def eur(x):
    return f"€{x / 1e6:.2f}M" if abs(x) >= 1e6 else f"€{x / 1e3:,.0f}k"


# Chart 1: net benefit vs save rate
s = np.linspace(0, 0.16, 200)
fig, ax = plt.subplots(figsize=(6.6, 2.9))
ax.axhline(0, color=MUTED, lw=1)
ax.plot(s * 100, (SLOPE * s - COST) / 1e3, color=BLUE, lw=2)
for x, lab, tx, ty in [(BREAK_EVEN, f"Break-even {BREAK_EVEN:.1%}", 5.0, -85), (0.04, "Rollout bar 4%", 7.0, 25),
                       (0.15, "Planning assumption 15%", 8.3, 560)]:
    y = (SLOPE * x - COST) / 1e3
    ax.plot(x * 100, y, "o", ms=7, color=NAVY if x != 0.04 else ORANGE, mec="white", mew=2, zorder=3)
    ax.annotate(f"{lab}\nnet {eur(SLOPE * x - COST)}", (x * 100, y), (tx, ty),
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set_xlabel("Save rate: share of contacted cancelers who keep their booking (%)")
ax.set_ylabel("Net benefit, 5 months (€k)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(figs / "net_benefit.png", dpi=220)
plt.close(fig)

# Chart 2: precision and recall by threshold
fig, ax = plt.subplots(figsize=(6.6, 2.7))
ax.plot(thr["threshold"] * 100, thr["recall"] * 100, color=BLUE, lw=2)
ax.plot(thr["threshold"] * 100, thr["precision"] * 100, color=ORANGE, lw=2)
ax.axvline(22, color=MUTED, lw=1, ls="--")
ax.text(23, 3, "Chosen threshold 22%", fontsize=8, color=INK)
ax.text(92, thr["recall"].iloc[-1] * 100 + 6, "Recall", color=INK, fontsize=8, ha="right")
ax.text(92, thr["precision"].iloc[-1] * 100 - 9, "Precision", color=INK, fontsize=8, ha="right")
ax.set_xlabel("Alert threshold: model's chance of cancellation (%)")
ax.set_ylabel("%")
ax.set_ylim(0, 105)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(["Recall (cancelers caught)", "Precision (alerts that are real)"], frameon=False, fontsize=8,
          loc="upper center", ncol=2)
ax.set_ylim(0, 118)
fig.tight_layout()
fig.savefig(figs / "threshold.png", dpi=220)
plt.close(fig)

# Chart 3: top features
top = imp.head(8)[::-1]
LABELS = {"deposit_type": "Deposit type", "country": "Guest country", "agent": "Travel agent",
          "market_segment": "Market segment", "previous_cancellations": "Previous cancellations",
          "total_of_special_requests": "Special requests", "lead_time": "Lead time (days ahead)",
          "required_car_parking_spaces": "Parking spaces requested", "customer_type": "Customer type"}
fig, ax = plt.subplots(figsize=(6.6, 2.6))
ax.barh([LABELS.get(i, i) for i in top.index], top.values, color=BLUE, height=0.6)
for y, v in enumerate(top.values):
    ax.text(v + 0.6, y, f"{v:.0f}%", va="center", fontsize=8, color=INK)
ax.set_xlabel("Share of the model's learning (total gain, %)")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(figs / "features.png", dpi=220)
plt.close(fig)

# ---------- PDF ----------
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.HexColor(NAVY),
                    spaceAfter=4)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=colors.HexColor(NAVY),
                    spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor(INK),
                      alignment=TA_LEFT, spaceAfter=4)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8, leading=10.5, textColor=colors.HexColor(INK2))
CELL = ParagraphStyle("c", parent=BODY, fontSize=8.8, leading=11, spaceAfter=0)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
META = ParagraphStyle("m", parent=BODY, fontSize=8.5, textColor=colors.HexColor(INK2))


def table(rows, widths, bold_rows=(), header=True, highlight=()):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) or i in bold_rows else CELL) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID))]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3fa")),
               ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(NAVY))]
    for r in highlight:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdf0e9")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, w=6.6, h=None):
    from PIL import Image as PI
    iw, ih = PI.open(figs / name).size
    return Image(str(figs / name), width=w * inch, height=w * inch * ih / iw)


def footer(c, d):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor(MUTED))
    c.drawString(0.75 * inch, 0.5 * inch, "Cancellation Outreach Pilot  |  Fictitious scenario for BAN 615, public "
                 "data. Money values use stated assumptions.")
    c.drawRightString(7.75 * inch, 0.5 * inch, f"Page {d.page}")
    c.restoreState()


P = lambda t, st=BODY: Paragraph(t, st)
story = []

# Page 1 - decision request
story += [P("Cancellation Outreach Pilot: Decision Request", H1),
          P("To: Revenue Director, City Hotel and Resort Hotel (fictitious)  |  From: Jamie Panek, Revenue "
            "Analytics  |  Date: 8 November 2026", META), Spacer(1, 6),
          P("Decision requested", H2),
          P("<b>Approve a 3-month randomized pilot</b> of predictive outreach at both hotels, with about one "
            "full-time staff member. At the end of the pilot, <b>roll out fully only if the measured save rate is "
            "4% or more</b>."),
          P("Why it matters", H2),
          P(f"From April to August 2017, <b>{A['cancel_rate']:.0%}</b> of bookings at the two hotels were canceled. "
            f"These cancellations represented <b>{eur(A['revenue_lost_to_cancellations'])}</b> in booked room revenue. "
            "A prediction model can flag likely cancelers on the day they book. Most of them cancel later, so staff "
            "have time to act."),
          P("Key numbers (tested on April-August 2017 bookings the model never saw)", H2),
          table([["Measure", "Value", "Meaning"],
                 ["Cancelers caught (recall)", f"<b>{A['recall']:.0%}</b>", "Share of real cancelers the model flags"],
                 ["Real cancelers among alerts (precision)", f"<b>{A['precision']:.0%}</b>",
                  "About 2 of 3 contacted guests were going to cancel"],
                 ["Contacts per day, full rollout", f"<b>{A['contacts_per_day']:.0f}</b>",
                  f"{A['flagged_per_day']:.0f} after booking + {A['contacts_per_day'] - A['flagged_per_day']:.0f} "
                  "at 30 days before arrival"],
                 ["Break-even save rate", f"<b>{BREAK_EVEN:.1%}</b>", "Outreach pays for itself above this level"],
                 ["Expected net benefit per 5 months", f"<b>{eur(SLOPE * 0.04 - COST)} to {eur(A['net_benefit'])}</b>",
                  "At a 4% save rate to a 15% save rate"]], [2.3, 1.5, 3.2]),
          P("Recommendations", H2),
          table([["#", "Action"],
                 ["1", "Score every new booking with the model on the day it is made."],
                 ["2", "Flag bookings with a predicted cancellation chance of <b>22% or more</b>."],
                 ["3", "Contact flagged guests the <b>day after booking</b> and again <b>30 days before arrival</b>."],
                 ["4", "Run a <b>3-month randomized pilot</b>: a computer assigns half of the flagged guests to "
                       "outreach and half to a no-contact control group."],
                 ["5", "Decision rule: save rate <b>4% or more: roll out</b>; 2.1% to 4%: review costs; "
                       "below 2.1%: stop."],
                 ["6", "Retrain the model every quarter and track precision and recall."],
                 ["7", "Do not use the model to set policy (for example deposit rules). It shows patterns, not causes."]],
                [0.35, 6.65]),
          PageBreak()]

# Page 2 - business case
story += [P("1. Business Case", H1),
          P("The value of outreach depends on one unknown number: the <b>save rate</b>. This is the share of "
            "contacted cancelers who keep their booking. The pilot will measure it. The chart shows net benefit for "
            "the April-August 2017 booking flow at each possible save rate."),
          P(f"<b>The program pays for itself when about {BREAK_EVEN:.1%} or more of contacted cancelers keep their "
            "booking.</b>", BODY),
          fig("net_benefit.png"),
          P("Results by hotel (planning assumption: 15% save rate)", H2),
          table([["", "Both hotels", "City Hotel", "Resort Hotel"],
                 ["Bookings (Apr-Aug 2017)", f"{A['bookings']:,}", f"{CITY['bookings']:,}", f"{RES['bookings']:,}"],
                 ["Cancel rate", f"{A['cancel_rate']:.1%}", f"{CITY['cancel_rate']:.1%}", f"{RES['cancel_rate']:.1%}"],
                 ["Revenue lost to cancellations", eur(A["revenue_lost_to_cancellations"]),
                  eur(CITY["revenue_lost_to_cancellations"]), eur(RES["revenue_lost_to_cancellations"])],
                 ["Flagged bookings", f"{A['flagged']:,}", f"{CITY['flagged']:,}", f"{RES['flagged']:,}"],
                 ["Contacts per day (1st + 2nd)", f"{A['contacts_per_day']:.0f}", f"{CITY['contacts_per_day']:.0f}",
                  f"{RES['contacts_per_day']:.0f}"],
                 ["Expected revenue saved", eur(A["expected_saved_revenue"]), eur(CITY["expected_saved_revenue"]),
                  eur(RES["expected_saved_revenue"])],
                 ["Contact cost", eur(A["contact_cost"]), eur(CITY["contact_cost"]), eur(RES["contact_cost"])],
                 ["<b>Expected net benefit</b>", f"<b>{eur(A['net_benefit'])}</b>", f"<b>{eur(CITY['net_benefit'])}</b>",
                  f"<b>{eur(RES['net_benefit'])}</b>"]], [2.5, 1.5, 1.5, 1.5]),
          Spacer(1, 6),
          P("Assumptions (all imaginary, for planning only)", H2),
          table([["Assumption", "Value", "Note"],
                 ["Cost per contact", "€5", "Staff time plus a small perk, such as a breakfast voucher"],
                 ["Save rate", "15% (planning)", "Unknown. The pilot measures it."],
                 ["Value of a kept booking", "Price per night x nights", "Does not subtract resale of canceled rooms"],
                 ["Second contact", "Only if the booking is still active", "Only for bookings made more than 30 days ahead"]],
                [1.7, 1.9, 3.4]),
          PageBreak()]

# Page 3 - pilot plan
n_pilot = round(A["flagged_per_day"] * 90)
story += [P("2. Pilot Plan and Staffing", H1),
          P("The model predicts <b>who</b> is likely to cancel. It cannot show whether outreach <b>changes</b> what "
            "guests do. A randomized pilot answers that question fairly. Seasons, prices, and demand affect both "
            "groups equally, so the difference between the groups shows the effect of outreach."),
          P("Design", H2),
          table([["Element", "Plan"],
                 ["Who is in the pilot", "Every new booking at both hotels with a predicted chance of 22% or more"],
                 ["Assignment", "A computer assigns each flagged booking at random: 50% outreach, 50% control (no contact)"],
                 ["Outreach", "Contact 1: the day after booking. Contact 2: 30 days before arrival, if still booked"],
                 ["Length", "3 months of new bookings, then follow each booking until its arrival date"],
                 ["Size", f"About {n_pilot:,} flagged bookings, about {n_pilot // 2:,} in each group"],
                 ["Main measure", "Save rate = (control cancel rate - outreach cancel rate) / control cancel rate"],
                 ["Smallest reliable effect", "About a 4% save rate (80% power, 5% significance level)"]],
                [1.8, 5.2]),
          P("Decision rule (agreed before the pilot starts)", H2),
          table([["Measured save rate", "Action"],
                 ["<b>4% or more</b>", "<b>Roll out</b> to all flagged guests at both hotels"],
                 ["2.1% to 4%", "Pays, but only a little. Review costs, then decide"],
                 ["Below 2.1%", "Stop. Outreach costs more than it saves"]], [2.0, 5.0], highlight=(1,)),
          P("Staffing and timeline", H2),
          table([["Phase", "Timing", "Contacts per day", "Staff (about 8 minutes per contact)"],
                 ["Setup: daily scoring, random assignment, contact scripts", "Month 0", "-", "Analyst + IT support"],
                 ["Pilot", "Months 1-3", f"about {A['contacts_per_day'] / 2:.0f}", "About 1 full-time"],
                 ["Follow-up and analysis", "Until the last pilot arrival", "Pilot contacts only", "Analyst"],
                 ["Full rollout (if approved)", "After decision", f"about {A['contacts_per_day']:.0f}",
                  "About 2 full-time"]], [2.6, 1.4, 1.3, 1.7]),
          PageBreak()]

# Page 4 - model evidence 1
names = {"lgbm": "LightGBM (boosted trees)", "xgboost": "XGBoost (boosted trees)", "catboost": "CatBoost (boosted trees)",
         "rf": "Random forest", "extra_tree": "Extra trees", "lrl1": "Logistic regression"}
val_f1 = {r["estimator"]: r["val_f1"] for r in am["per_estimator"]}
# show a test F1 only when the refitted setup is the one behind the validation score
test_f1 = {m: t for m, v, t in zip(comp["model"], comp["val_f1"], comp["test_f1"]) if abs(v - val_f1[m]) < 0.002}
rows = [["Model type", "Validation F1", "Test F1"]]
for est in sorted(val_f1, key=lambda e: -val_f1[e]):
    rows.append([names[est], f"{val_f1[est]:.3f}", f"{test_f1[est]:.3f}" if est in test_f1 else "-"])
story += [P("3. Model Evidence: How We Built and Tested It", H1),
          P("Data", H2),
          P("Public Hotel Booking Demand data (Antonio, Almeida and Nunes, 2019; Kaggle): 119,390 bookings for a "
            "city hotel and a resort hotel in Portugal, with arrivals from July 2015 to August 2017. After cleaning, "
            "119,208 bookings and 26 booking features remain."),
          P("Steps that keep the test honest", H2),
          table([["Step", "What we did", "Why"],
                 ["Only facts known at booking", "Removed final status, status date, assigned room, and booking changes",
                  "These are known only later. They would make the model look better than it is"],
                 ["Repeated rows kept together", "Identical rows (often group bookings) stay in the same set",
                  "A test row must not have an exact copy in training"],
                 ["Test on the future", "Train: July 2015-March 2017. Test: April-August 2017",
                  "Copies real use: learn from the past, predict the future"],
                 ["Model selection without the test", "AutoML chose the model on the latest 20% of training rows",
                  "The test set was used once, at the end"]], [1.7, 2.8, 2.5]),
          P("Model comparison (AutoML, FLAML, 10-minute search, measure: F1)", H2),
          P("F1 balances catching cancelers (recall) and alert quality (precision). Test F1 is shown for the model "
            "types whose best setup was refitted; other types were ranked on validation only.", SMALL),
          table(rows, [3.0, 2.0, 2.0], highlight=(1,)),
          Spacer(1, 4),
          P(f"<b>Winner: LightGBM.</b> It adds the scores of {am['best_config']['n_estimators']} small decision trees. "
            "Each tree corrects the errors of the trees before it. Its validation F1 (0.703) and test F1 (0.712) are "
            "close, so its quality held on future bookings. Larger setups did worse on the latest months, which "
            "suggests that simple patterns last longer over time."),
          PageBreak()]

# Page 5 - model evidence 2
tp, fp, fn = int(r22["TP"]), int(r22["FP"]), int(r22["FN"])
tn = A["bookings"] - tp - fp - fn
story += [P("4. Model Evidence: Results at the Chosen Threshold", H1),
          P("Confusion matrix: test period, threshold 22%", H2),
          table([["", "Model flags (chance 22% or more)", "Model does not flag"],
                 ["<b>Guest canceled</b>", f"<b>{tp:,}</b> correct alerts", f"{fn:,} missed cancellations"],
                 ["<b>Guest stayed</b>", f"{fp:,} false alarms (cost: one contact each)", f"<b>{tn:,}</b> correct no-alert"]],
                [1.6, 2.8, 2.6]),
          P(f"Precision {r22['precision']:.0%}  |  Recall {r22['recall']:.0%}  |  F1 {r22['f1']:.3f}  |  "
            f"ROC AUC {am['test']['roc_auc']:.3f}", SMALL),
          P("Threshold trade-off", H2),
          P("<b>A 22% threshold gives the best balance (highest F1): it catches about 85% of cancelers, and about 2 "
            "of 3 alerts are real.</b> A higher threshold gives fewer, surer alerts, but misses more cancelers."),
          fig("threshold.png", h=2.7),
          P("What the model relies on most", H2),
          P("<b>Deposit type, guest country, and travel agent carry most of the model's learning.</b> These are "
            "patterns, not causes. For example, non-refundable deposits show a 99% cancel rate, but the deposit does "
            "not cause the cancellation."),
          fig("features.png"),
          PageBreak()]

# Page 6 - risks
story += [P("5. Risks, Limits, and Next Steps", H1),
          table([["Risk or limit", "Effect", "How we handle it"],
                 ["Save rate is unknown", "All money figures could be too high or too low",
                  "The randomized pilot measures it before rollout"],
                 ["Old data (2015-2017)", "Guest behavior may have changed since then",
                  "Retrain on recent bookings before the pilot; retrain every quarter"],
                 ["Test covers spring and summer only", "Results in autumn and winter may differ",
                  "Track precision and recall each month during the pilot"],
                 ["Guest country may be updated at check-in", "Part of the country signal may not be available at "
                  "booking", "Confirm with the reservations team when country is recorded"],
                 ["Guest annoyance and contact rules", "Too many contacts may hurt guest goodwill",
                  "Limit to two contacts. Follow consent and privacy rules"],
                 ["Patterns are not causes", "Managers may change policy based on top features",
                  "Use the model only to decide whom to contact"],
                 ["Revenue value is gross", "Some canceled rooms are resold, so the true loss is smaller",
                  "Measure net loss per cancellation in the pilot"]], [2.0, 2.4, 2.6]),
          P("Next steps", H2),
          table([["#", "Step", "Owner"],
                 ["1", "Approve the pilot and one full-time outreach role", "Revenue Director"],
                 ["2", "Retrain the model on the latest 24 months of bookings", "Revenue Analytics"],
                 ["3", "Build daily scoring and random assignment into the booking system", "Revenue Analytics + IT"],
                 ["4", "Write the contact scripts and the perk offer", "Front office"],
                 ["5", "Run the pilot for 3 months; report the save rate against the 4% rule", "Revenue Analytics"]],
                [0.35, 4.85, 1.8]),
          Spacer(1, 10),
          P("Data source: Antonio, N., de Almeida, A., and Nunes, L. (2019). Hotel booking demand datasets. Data in "
            "Brief, 22, 41-49. Kaggle: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand. "
            "This report is a fictitious business scenario prepared for BAN 615 at Quinnipiac University.", SMALL)]

pdf_path.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.8 * inch, title="Cancellation Outreach Pilot - Decision Report",
                        author="Jamie Panek")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("written", pdf_path)
