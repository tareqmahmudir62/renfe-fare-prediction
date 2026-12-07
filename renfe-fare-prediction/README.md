# Predicting Spanish high-speed rail fares before booking

Can a regression model tell a traveller what a Renfe ticket will cost, using only what is known
at search time? And how well does that work month by month?

Case study for the Emerging Tech & AI course, HTW Berlin, second semester. Author: Tareq Mahmud.
 
![Model comparison on the test set with 95% confidence intervals](charts/15_model_comparison.png)

## Result in one paragraph

A random forest predicts ticket prices for months it never saw with a **12.8% mean absolute
percentage error (MAPE; 95% CI 11.5–14.2%)**, against 20.6% for a naive lookup of the median
price of the same route, class and fare. 59% of test tickets are predicted within ±10% of the
real price. Service and timing drive the price (route, fare, class, trip duration, departure
hour, weekday, lead time); the month itself added nothing on unseen months. The data covers
April to October 2019 only, so every claim here is limited to that window.

| Model | MAPE (95% CI) | MAE | R² |
|---|---|---|---|
| Naive lookup (route + class + fare) | 20.6% (19.0–22.4) | €8.75 | 0.662 |
| Linear regression | 17.3% (16.2–18.5) | €7.63 | 0.779 |
| KNN (k = 5) | 13.8% (12.5–15.2) | €6.13 | 0.797 |
| **Random forest (chosen on validation)** | **12.8% (11.5–14.2)** | **€5.73** | **0.828** |
| Gradient boosting (LightGBM) | 12.8% (11.5–14.1) | €5.67 | 0.842 |

Random forest and gradient boosting are a statistical tie (paired difference +0.07 points,
95% CI −0.05 to +0.18). The forest is kept because it was chosen on the validation window
before the test set was used.

## Question, data and approach

- **Task:** supervised regression. The label is a price in euros, so the loss and metrics are
  regression ones (MAE, RMSE, R², MAPE), not precision or recall. It is a forecast of the
  quoted price, not a causal estimate: nothing here shows that booking earlier *causes* a saving.
- **Data:** 7,671,354 price quotes scraped from renfe.com, 9 columns, 8 routes (all to or from
  Madrid), departures 12 April – 20 October 2019. One row is one quote for one train on one
  search day, not a sale, so rows are not independent. The file does not match its Zenodo
  description (2.4 M rows, Madrid–Barcelona, a full year); see `data/README.md`.
- **Cleaning:** rows without a price (7.4%, mostly sold-out fares) are removed, not imputed;
  duplicates, €0 prices and quotes scraped after departure are removed; 7,080,290 rows remain.
  High prices are real first-class fares, so they are kept and the model predicts log(1 + price).
- **Split:** 80/20 by departure date (test from 26 July), with the last 15% of the training
  period (9–25 July) as a validation window. A random split would leak near-identical quotes of
  the same train into the test set.
- **Features:** 17 candidates; 10 kept after permutation importance on validation dates and a
  test on unseen months (month, quarter and season features did not help predict an unseen
  June or July).
- **Models:** linear regression, KNN, random forest and LightGBM, tuned on the validation
  window and evaluated once on the test set, on a 1-million-row sample.
- **Uncertainty:** 95% confidence intervals from a day-block bootstrap (2,000 resamples of the
  87 test departure days). A row-level bootstrap gives a far too narrow 12.76–12.93%, because
  rows are repeated quotes of the same trains.

## What the model can and cannot predict

![Actual vs predicted price by days searched before departure](charts/21_prediction_by_lead_time.png)

It predicts the price quoted for a given route, train, class and fare, on a given weekday and
hour, searched up to 60 days ahead. On Madrid–Valencia the predicted curve follows the real rise
towards departure; on Madrid–Barcelona it stays flat, because that service cost about €78–82 at
every lead time in the training months, while August tickets bought far ahead were cheaper.

It cannot speak to winter, Christmas or Easter prices, year-on-year change, prices after Spain
opened high-speed rail to competitors from 2020, whether a ticket will sell out, or routes
outside the eight in the data. Accuracy drops the further a month is from the training data:
7.6% MAPE in late July, 16.2% in August, 9.7% in September, 14.6% in October.

## Repository contents

```
renfe_price_prediction.ipynb   executed notebook: code, outputs and charts
renfe_price_prediction.py      the same code as a plain Python script
requirements.txt               package versions used
data/README.md                 where to download the data (the CSV is not in this repo)
charts/                        every chart the notebook saves
out/results.json               every number quoted above, written by the notebook
```

## How to run

1. Python 3.13 was used (the versions in `requirements.txt`). Create an environment and install the packages:
   ```
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Download `renfe.csv` as described in `data/README.md` and put it at `data/renfe.csv`.
3. Run the analysis in one of three ways:
   - open `renfe_price_prediction.ipynb` and run all cells top to bottom,
   - run the notebook from the command line:
     `jupyter nbconvert --to notebook --execute renfe_price_prediction.ipynb`, or
   - run the plain script from the repo root: `python renfe_price_prediction.py`.

   A full run takes about 10–20 minutes. The CSV is about 750 MB, so 8 GB of RAM or more is
   recommended. Charts are written to `charts/` and numbers to `out/results.json`. The random
   seed is fixed, so a re-run reproduces the numbers above.

## Data source and licence

- Xing, Z., Xing, C., Pan, M. & Gou, X. (2026). *Spanish High-Speed Rail (Renfe) Pricing Data*
  [Data set]. Zenodo. https://doi.org/10.5281/zenodo.18466145. Licence: CC BY 4.0.
- The same renfe.com scrape was first released on Kaggle as *Spanish High Speed Rail System
  Ticket Pricing* (https://www.kaggle.com/thegurusteam/spanish-high-speed-rail-system-ticket-pricing),
  compiled by Pedro Muñoz and David Cañones under GPL-2.

The data is not redistributed here. The charts are derived from it and keep its attribution.

## AI usage

The author understands every step applied (EDA, cleaning, feature engineering, models, evaluation and charts) and can explain each line of the code. Claude Code and GitHub Copilot were used while building and comparing the models, and Git for version control. The slides were generated with Claude, following the author's instructions on which steps and results to show. A Claude skill (unslop) was then used to restyle the slides' design, fonts and colours.

## Licence

Code: MIT (see `LICENSE`). Data: see the licences above.
## Licence

Code: MIT (see `LICENSE`). The MIT licence does not cover the data.

Data: not included in this repository. Download it from
[Zenodo](https://doi.org/10.5281/zenodo.18466145) (see `data/README.md`). It is published there
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you may reuse it if you credit
the authors (Xing, Xing, Pan & Gou, 2026). The original scrape was released on
[Kaggle](https://www.kaggle.com/thegurusteam/spanish-high-speed-rail-system-ticket-pricing)
under [GPL-2](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html). Check both licences
before reusing the data.