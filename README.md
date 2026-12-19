# A closer look at a nearest-neighbor classifier

This Python exercise predicts the binary `Loan_Status` label in a historical dataset. It prints a predicted class for each row and counts how often the class matches the recorded label. The most useful lesson is how easily a small test set can make a classifier look effective.

[Python implementation](script.py) · [Dataset](loan.csv)

## Reproduce the example

From the repository root, use Python 3 with NumPy, pandas and scikit-learn. The script downloads the CSV from the repository’s main branch, so it needs an internet connection even with a local checkout.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy pandas scikit-learn
.venv/bin/python script.py
```

Enter **5** for K and **10** for N. The script holds out the final ten rows in file order. With the [480-row dataset used here](https://github.com/nickswanson15/MachineLearningBankLoans/blob/f8232737d8b8e0b52b272bb9d146af90d7344ebc/loan.csv), the run printed `9 / 10 successful predictions!`

| Method | Correct on those ten rows |
| --- | ---: |
| Original script with K set to 5 | 9 |
| Always predict the most common training label | 9 |

Of the first 470 rows, 323 have label 1. Nine of the final ten rows also have label 1. A rule that ignores every feature and always predicts 1 ties the classifier on this example. The two methods make different mistakes.

## Where the implementation changes the result

- **Scaling.** The script fits `MinMaxScaler` to the entire table before splitting it. The held-out rows can influence the feature ranges used to compute distances.
- **Candidate selection.** The loop stops at `len(prev) - 1`, excluding the last training row. This example compares each test row with 469 candidates.
- **Voting.** The loop uses `range(0, k-1)`. K set to 5 counts four votes, which allows a tie. K set to 1 leaves the vote list empty.

## A better experiment

Separate features and labels, reserve a stratified test set and fit preprocessing on the training features alone. Include every training row, count exactly K neighbors and test the one-neighbor case by hand. Compare the resulting confusion matrix with a majority-class baseline on the same unseen rows.

The original code is preserved as a classroom exercise. It produces class labels and has no probability calibration step. It should never be used to make lending decisions.

[Nick Swanson](https://www.linkedin.com/in/nickswanson15) · [Engineering projects](https://nickswanson15.github.io/projects/)
