# Hotel Cancellation Prediction

**Can a hotel predict which bookings will cancel early enough to try to save them?**

I built a classification model that flags likely cancellations on the day a booking is made, then turned it into a business case for a guest outreach program. This was a course project for my MS in Applied AI and Business Analytics at Quinnipiac University. It uses public data and a fictitious hotel group.

📄 **[Read the decision report (PDF)](Cancellation_Outreach_Decision_Report.pdf)**

## The problem
Between April and August 2017, 41% of bookings at the two hotels were canceled. That was €5.97M in booked room revenue.

## Results
Tested on April–August 2017 bookings that the model never saw:

| Measure | Result |
|---|---|
| Cancellations caught (recall) | 85% |
| Flagged guests who really canceled (precision) | 69% |
| Break-even save rate for outreach | 2.1% |
| Expected net benefit over 5 months | €85k–€580k (4%–15% save rate) |

**Recommendation:** run a 3-month randomized pilot. Flag bookings with a predicted cancellation chance of 22% or more, contact those guests the day after booking and again 30 days before arrival, and roll out fully only if the measured save rate is 4% or more.

## Approach
1. **Data checks:** inspected the data and checked for and removed leakage columns (fields that reveal the outcome) and checked for duplicate bookings.
2. **Time-based split:** trained on earlier bookings and tested on later ones, the way the model would be used in practice.
3. **Modeling:** compared models with FLAML AutoML against simple baselines.
4. **Threshold choice:** chose the 22% alert cutoff by weighing cancellations caught against daily contact volume.
5. **Business case:** estimated net benefit across a range of save rates and designed a pilot to measure the real one.

## Repository contents
- `code/`: Python scripts, numbered in run order (inspection → leakage checks → modeling → threshold → business case → report)
- `results/`: model comparison, feature importance, threshold table and business-case figures
- `figures/`: charts used in the report
- `Cancellation_Outreach_Decision_Report.pdf`: the final report for decision-makers

## Data
[Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Antonio, Almeida and Nunes, 2019) from Kaggle: 119,390 bookings. The data is not included here. Download it from Kaggle to run the code.

**Tools:** Python, pandas, scikit-learn, FLAML, matplotlib
