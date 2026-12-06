<div align="center">

<img src="assets/Logistic-Regression-cover-rounded.png" alt="Logistic Regression cover" width="100%" />

# Logistic Regression

**Binary logistic regression written from scratch with NumPy, predicting whether a customer buys from their age and salary, reaching 87.5% test accuracy, the same as scikit-learn on the same split.**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
</p>

<a href="https://khaledashraf.vercel.app/en/projects/logistic-regression"><b>Portfolio</b></a> &nbsp;•&nbsp; <a href="https://github.com/KhaledAshrafH/Logistic-Regression/issues"><b>Report an Issue</b></a>

</div>

---

## 📖 About

**Logistic Regression** predicts whether a customer **buys (1) or not (0)** from just two facts: their **age** and **salary**. The sigmoid model, the gradient-descent training loop, the predictions and the accuracy are all written **from scratch** with NumPy. No model from a library is used.

| | |
|---|---|
| 🗂️ **Dataset** | `customer_data.csv`: 400 customers · `age` (18–60), `salary` (15,000–150,000), `purchased` (257 no / 143 yes) |
| ✂️ **Split** | First **320** rows train, last **80** test (50 no / 30 yes) |
| 🧮 **Training** | Batch gradient descent · learning rate **0.2** · **10,000** iterations · random starting weights |
| 🎯 **Accuracy** | **87.5%** (70 of 80) on every run |
| ✅ **Checked against scikit-learn** | `LogisticRegression` on the same split also scores **87.5%** |

## 🔄 How It Works

```mermaid
flowchart LR
    A[customer_data.csv<br/>400 customers] --> B[Min–max scale<br/>age, salary → 0–1]
    B --> C[Split<br/>320 train · 80 test]
    C --> D[Gradient descent<br/>10,000 steps, α = 0.2]
    D --> E[Sigmoid probability<br/>for each test customer]
    E --> F{p ≥ 0.5?}
    F -- yes --> G[Buys · 1]
    F -- no --> H[Does not buy · 0]
    G --> I[Accuracy]
    H --> I
```

| Step | Formula | Code |
|---|---|---|
| Hypothesis | h(x) = 1 / (1 + e^−(w·x + b)) | `Sigmoid_Hypothesis` |
| Update | w ← w + (α / m) · Xᵀ(y − h) · b ← b + (α / m) · Σ(y − h) | `gradient_descent` |
| Prediction | 1 if h(x) ≥ 0.5, else 0 | `predict` |
| Accuracy | correct predictions ÷ test customers | `calc_accuracy` |

The update climbs the log-likelihood, which is the same as gradient descent on the log-loss. The bias `b` is kept separate from the weights `w`.

## 📊 Results

`main.py` prints the 80 test predictions and the accuracy:

```text
[0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, …, 0, 1, 1]
Accuracy : 87.5%
```

The learned boundary is a straight line in the age–salary plane. Older customers and customers with higher salaries fall on the "buys" side:

<p align="center">
  <img src="assets/logreg-boundary.png" alt="The 80 test customers by age and salary, with the straight decision boundary; 70 are classified correctly" width="85%" />
</p>

| | Predicted: does not buy | Predicted: buys |
|---|:-:|:-:|
| **Did not buy** (50) | ✅ 48 | ❌ 2 |
| **Bought** (30) | ❌ 8 | ✅ 22 |

Five of the eight missed buyers are aged 45–49 with salaries under 45,000. A straight line cannot separate them from the many non-buyers with similar salaries.

## 🛠️ Tech Stack

| Area | Technologies |
|---|---|
| **Language** | Python 3 |
| **Model** | Logistic regression from scratch: sigmoid hypothesis, batch gradient descent, 0.5 threshold |
| **Data** | pandas (loading), NumPy (min–max scaling, matrix maths) |

## 📁 Project Structure

```text
Logistic-Regression
├── main.py              # LogisticRegression class, scaling, split, training, accuracy
├── customer_data.csv    # 400 customers: age, salary, purchased
└── LICENSE.md
```

## 🚀 Getting Started

**Prerequisites:** Python 3.8 or newer.

```bash
git clone https://github.com/KhaledAshrafH/Logistic-Regression.git
cd Logistic-Regression
pip install numpy pandas
python main.py
```

To experiment, change the learning rate (`0.2`, passed to `LogisticRegression(...)`), the number of iterations (`range(10000)` in `train`), or the split (`X[0:320]` / `X[320:]`) in `main.py`.

## 👥 Team

| Name | GitHub |
|---|---|
| Khaled Ashraf Hanafy | [@KhaledAshrafH](https://github.com/KhaledAshrafH) |
| Noura Ashraf Abdelnaby | [@NouraAshraff](https://github.com/NouraAshraff) |

## 📄 License

Distributed under the **MIT License**. See [`LICENSE.md`](LICENSE.md) for details.

---

<div align="center">
  <sub>Built by <a href="https://github.com/KhaledAshrafH">Khaled Ashraf</a> &nbsp;·&nbsp; <a href="https://khaledashraf.vercel.app/en">Portfolio</a> &nbsp;·&nbsp; <a href="https://linkedin.com/in/5aleda4rf">LinkedIn</a></sub>
  <br />
  <sub>If you find this project useful, consider giving it a ⭐</sub>
</div>
