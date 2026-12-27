# Fraud Detection for Online Transactions

Detecting fraudulent e-commerce purchases when only about 1% of transactions are fraud. The project covers data exploration, feature engineering, a logistic regression baseline, a random forest, and a test of SMOTE oversampling.

## Key findings

- **One pattern explains about half of the fraud.** 739 of the 1,415 fraudulent purchases (52%) happened exactly one second after signup, and no legitimate purchase did. All 739 fall between January 1 and January 13, 2015, which looks like a single automated attack.
- **The random forest mostly learned that pattern.** It catches 52% of fraud with no false positives. The rule "purchase within 60 seconds of signup" flags exactly the same transactions in the test set.
- **SMOTE did not help.** Precision fell from 1.00 to 0.03. Most of that drop comes from a feature engineering bug, described under [Known limitations](#known-limitations), but SMOTE brings no gain once the bug is fixed.

## Data

| File | Contents |
| --- | --- |
| `data/imbalancedFraudDF.csv` | 138,376 transactions from 2015, one per user, with a `class` label (1 = fraud, 1.02% of rows) |
| `data/IpAddress_to_Country.csv` | 138,846 IP address ranges mapped to countries |

Each transaction has signup and purchase times, purchase value, device ID, traffic source, browser, sex, age and IP address. The files come from [loganlaioffer/fraudDetection](https://github.com/loganlaioffer/fraudDetection).

The remaining files in `data/` (`tr_server_data.csv`, `cv_*.csv`, `test_*.csv`) came with the same source. They are not transaction data and are not used here.

## Method

1. **Enrich:** map each IP address to a country.
2. **Engineer features:** time from signup to purchase, time of day, day of year, and the number of transactions sharing a device, IP address or country.
3. **Split:** 80% training, 20% test, at random.
4. **Train:** logistic regression and random forest, then a random forest on SMOTE-balanced training data.
5. **Evaluate:** precision, recall, F1, ROC AUC and the confusion matrix. Accuracy is not useful here, because predicting "not fraud" every time would score 99%.

## Results

Test set: 27,676 transactions, 288 of them fraud, at the default 0.5 threshold.

| Model | Precision | Recall | Fraud caught | False positives |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.90 | 0.03 | 9 | 1 |
| Random forest | 1.00 | 0.52 | 151 | 0 |
| Random forest + SMOTE | 0.03 | 0.63 | 181 | 5,993 |

## Known limitations

- **Country counts are inconsistent between training and test data.** `n_country_shared` is counted separately in each set, so test values are about four times too small. This causes most of the false positives in the SMOTE model. In a separate check, using the training counts for both sets cut them from about 6,000 to 18.
- **Device and IP counts look ahead.** They include transactions that happened later, which a live system could not see.
- **The random split is optimistic.** It spreads the January attack across both sets. A model trained on earlier transactions and tested on later ones would see none of that attack in the test period, so the results above do not show how well the model would catch new fraud.

## Next steps

- [ ] Count devices, IPs and countries using only earlier transactions
- [ ] Split by time, and report results with and without the January attack
- [ ] Compare against the signup-speed rule as a baseline
- [ ] Add XGBoost, using PR AUC as the main metric
- [ ] Choose the decision threshold from the cost of missed fraud, false declines and manual review

## Run it

Requires Python 3.11 or later.

```bash
git clone https://github.com/nicolegu/fraud_detection.git
cd fraud_detection
pip install pandas numpy matplotlib scikit-learn imbalanced-learn notebook
jupyter notebook Fraud_Detection.ipynb
```

The full notebook takes a minute or two to run.

## Repository layout

```
├── Fraud_Detection.ipynb   # Exploration, features, models and evaluation
├── data/                   # Transactions and IP lookup table
└── images/                 # Exploration charts
```
