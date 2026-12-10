# LDA vs QDA on the Smarket stock data

A comparison of Linear and Quadratic Discriminant Analysis on the classic ISLR chapter 4
exercise: predict whether the S&P 500 went **Up** or **Down** on a given day from the previous
two days' returns (`Lag1`, `Lag2`). Homework for Machine Learning and Pattern Recognition
(Bahçeşehir University).

## Results

| Model | Accuracy | Recall (Up) | Recall (Down) |
|---|---|---|---|
| LDA | 0.56 | 0.75 | 0.32 |
| QDA | **0.60** | 0.86 | 0.27 |

Confusion matrices on the 2005 test set (rows: actual Down / Up; columns: predicted Down / Up):

```
LDA            QDA
[[ 35  76]     [[ 30  81]
 [ 35 106]]     [ 20 121]]
```

Both models lean towards predicting Up. Two lagged returns carry little signal, so neither is
far above chance. This matches the result in ISLR.

The full write-up, including priors, group means and LDA coefficients, is in
[`report.pdf`](report.pdf).

## Setup

- Data: `smarket.csv` (daily S&P 500 returns, 2001–2005).
- Train on 2001–2004, test on 2005 (252 trading days).
- Features: `Lag1`, `Lag2`.

## Run it

```bash
pip install -r requirements.txt
python lda_qda_smarket.py
```

## License

Code under the [MIT License](LICENSE). `smarket.csv` is the Smarket dataset from the ISLR book and
stays under its original terms.
