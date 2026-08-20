"""
Builds notebook/Fair_Resume_Job_Matcher.ipynb from code/markdown cell strings.
Run once with: python build_notebook.py
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------------
md("""# Fair Resume-Job Matcher

A machine learning pipeline that classifies candidate-job fit from resume and
job-description text, with a built-in **fairness evaluation** to check for
demographic bias in the model's predictions.

**Stack:** Python, Pandas, NumPy, scikit-learn, Jupyter, Git

**Pipeline overview**
1. Load & explore the resume/job dataset
2. Feature engineering with TF-IDF vectorization
3. Train/test split
4. Train two models: Logistic Regression and a Neural Network (MLP)
5. Evaluate accuracy, precision, and recall
6. Run a demographic parity fairness check across candidate groups
7. Discuss results, limitations, and next steps
""")

# ---------------------------------------------------------------------
md("## 1. Setup & Data Loading")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

RANDOM_STATE = 42
pd.set_option("display.max_colwidth", 120)
""")

code("""df = pd.read_csv("../data/resume_job_dataset.csv")
print(f"Dataset shape: {df.shape}")
df.head()
""")

md("""**About the data.** This dataset is *synthetically generated* (see
`src/generate_data.py`) because real resume/job data is sensitive personal
information that shouldn't be published in a portfolio project. Each row
pairs a synthetic resume with a synthetic job posting for one of six roles
(Data Analyst, Software Engineer, ML Engineer, Product Manager, UX Designer,
DevOps Engineer). A `label` of 1 means the candidate is a good fit for the
role based on skill overlap and experience requirements.

Each resume also carries a `group` attribute (`A`/`B`) standing in for a
protected demographic characteristic (e.g., one that could be inferred from
a name in a real resume). The generator intentionally injects a *small,
documented* amount of group-correlated label noise, simulating the kind of
historical bias that shows up in real hiring data, so that the fairness
section below has a genuine gap to detect rather than a synthetic dataset
that is trivially "fair" by construction.
""")

code("""print(df["label"].value_counts(normalize=True).rename("proportion"))
print()
print(df["group"].value_counts())
print()
print(df["role"].value_counts())
""")

code("""fig, axes = plt.subplots(1, 3, figsize=(14, 4))

df["label"].value_counts().plot(kind="bar", ax=axes[0], color=["#c0392b", "#2c7a4b"])
axes[0].set_title("Label distribution (0 = no fit, 1 = fit)")
axes[0].set_xticklabels(["No fit", "Fit"], rotation=0)

df["group"].value_counts().plot(kind="bar", ax=axes[1], color="#3d5a80")
axes[1].set_title("Group distribution")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)

df["role"].value_counts().plot(kind="bar", ax=axes[2], color="#8e44ad")
axes[2].set_title("Role distribution")
axes[2].tick_params(axis="x", rotation=60)

plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------------
md("""## 2. Feature Engineering — TF-IDF Vectorization

We convert each resume + job-description pair into a single text blob and
vectorize it with **TF-IDF (Term Frequency – Inverse Document Frequency)**.
TF-IDF weights terms by how distinctive they are to a document relative to
the whole corpus, which works well as a lightweight, interpretable baseline
for short structured text like resumes and job postings.
""")

code("""X_text = df["combined_text"]
y = df["label"]
groups = df["group"]

vectorizer = TfidfVectorizer(
    max_features=1500,
    ngram_range=(1, 1),
    stop_words="english",
    min_df=2,
    sublinear_tf=True,
)

X_tfidf = vectorizer.fit_transform(X_text)
print(f"TF-IDF matrix shape: {X_tfidf.shape}")
""")

md("Split into train/test sets. We keep the `group` labels aligned with the split so we can run the fairness check on the held-out test set later.")

code("""X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(
    X_tfidf, y, groups,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"Train size: {X_train.shape[0]}   Test size: {X_test.shape[0]}")
""")

# ---------------------------------------------------------------------
md("""## 3. Model Training

We train and compare two classifiers:

- **Logistic Regression** — a strong, interpretable linear baseline
- **Multi-Layer Perceptron (MLP)** — a small neural network that can capture
  non-linear interactions between terms
""")

code("""log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
log_reg.fit(X_train, y_train)

y_pred_lr = log_reg.predict(X_test)
""")

code("""mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation="relu",
    alpha=1e-4,
    max_iter=800,
    random_state=RANDOM_STATE,
    early_stopping=True,
)
mlp.fit(X_train, y_train)

y_pred_mlp = mlp.predict(X_test)
""")

# ---------------------------------------------------------------------
md("## 4. Model Evaluation — Accuracy, Precision, Recall")

code("""def evaluate(name, y_true, y_pred):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

results = pd.DataFrame([
    evaluate("Logistic Regression", y_test, y_pred_lr),
    evaluate("MLP (Neural Network)", y_test, y_pred_mlp),
]).set_index("model")

results.round(3)
""")

code("""results[["accuracy", "precision", "recall", "f1"]].plot(
    kind="bar", figsize=(8, 5), ylim=(0, 1), rot=0
)
plt.title("Model performance comparison")
plt.ylabel("Score")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
""")

code("""print("Logistic Regression — classification report")
print(classification_report(y_test, y_pred_lr, target_names=["No fit", "Fit"]))

print("MLP — classification report")
print(classification_report(y_test, y_pred_mlp, target_names=["No fit", "Fit"]))
""")

code("""for name, y_pred in [("Logistic Regression", y_pred_lr), ("MLP", y_pred_mlp)]:
    cm = confusion_matrix(y_test, y_pred)
    print(f"{name} confusion matrix:\\n{cm}\\n")
""")

# ---------------------------------------------------------------------
md("""## 5. Fairness Evaluation — Demographic Parity Check

Accuracy alone can hide unequal treatment across groups. We apply a core
**Responsible AI / AI Ethics** technique: a **demographic parity** check.

Demographic parity asks: *does the model predict a positive outcome ("fit")
at roughly the same rate for every demographic group, regardless of group
membership?*

$$\\text{Selection Rate}_g = \\frac{\\#\\{\\hat{y}=1 \\mid \\text{group}=g\\}}{\\#\\{\\text{group}=g\\}}$$

$$\\text{Demographic Parity Difference} = \\left| \\text{Selection Rate}_A - \\text{Selection Rate}_B \\right|$$

A large gap suggests the model systematically favors one group over another
independent of actual qualification, which is a red flag in any
resume-screening tool. A common (not legally binding) rule of thumb is the
**"80% rule"**: if the selection rate of the lower-selected group is under
80% of the higher-selected group's rate, the model may show adverse impact.
""")

code("""def demographic_parity_report(y_pred, groups_test, model_name):
    tmp = pd.DataFrame({"group": groups_test.values, "prediction": y_pred})
    selection_rates = tmp.groupby("group")["prediction"].mean()

    dp_difference = selection_rates.max() - selection_rates.min()
    dp_ratio = selection_rates.min() / selection_rates.max() if selection_rates.max() > 0 else np.nan

    print(f"--- {model_name} ---")
    print("Selection rate (predicted 'fit' rate) by group:")
    print(selection_rates.round(3))
    print(f"Demographic parity difference: {dp_difference:.3f}")
    print(f"Demographic parity ratio (80% rule threshold = 0.80): {dp_ratio:.3f}")
    flag = "POTENTIAL BIAS FLAGGED (ratio < 0.80)" if dp_ratio < 0.80 else "within 80% rule threshold"
    print(f"Status: {flag}\\n")

    return {"model": model_name, **selection_rates.to_dict(),
            "dp_difference": dp_difference, "dp_ratio": dp_ratio}

fairness_results = pd.DataFrame([
    demographic_parity_report(y_pred_lr, groups_test, "Logistic Regression"),
    demographic_parity_report(y_pred_mlp, groups_test, "MLP (Neural Network)"),
]).set_index("model")

fairness_results.round(3)
""")

code("""fairness_results[["A", "B"]].plot(
    kind="bar", figsize=(7, 5), ylim=(0, 1), rot=0,
    color=["#3d5a80", "#ee6c4d"]
)
plt.axhline(y=fairness_results[["A", "B"]].values.max() * 0.8, color="gray",
            linestyle="--", label="80% rule threshold (relative to max rate)")
plt.title("Predicted 'fit' selection rate by group")
plt.ylabel("Selection rate")
plt.legend()
plt.tight_layout()
plt.show()
""")

md("""**Interpreting the result.** Because the training data itself contains a
small amount of injected group-correlated label noise (see `generate_data.py`,
`inject_group_bias`), a well-fit model is *expected* to partially reproduce
that gap in its predictions — this is exactly the failure mode demographic
parity checks are designed to catch. In a real deployment, a flagged gap
would trigger next steps such as:

- Auditing the training data for historical bias before trusting the model
- Reweighing or resampling training examples to reduce label imbalance across groups
- Removing or obfuscating features that proxy for the protected attribute
- Applying a fairness-aware post-processing step (e.g. per-group decision thresholds), or a fairness-constrained training objective
- Reporting both predictive performance *and* fairness metrics together, since optimizing one can trade off against the other
""")

# ---------------------------------------------------------------------
md("""## 6. Conclusions & Next Steps

**Summary**
- Both Logistic Regression and an MLP classifier were trained on TF-IDF
  features of paired resume/job-description text to predict candidate-job fit.
- Model quality was measured with accuracy, precision, and recall on a held-out test set.
- A demographic parity fairness check was layered on top of standard
  evaluation to catch group-level disparities in predictions that accuracy
  alone would miss.

**Limitations**
- The dataset is synthetic; a production system would need real (properly
  consented and anonymized) resume data and a validated ground-truth fit label.
- Demographic parity is only one of several fairness definitions (others
  include equalized odds and predictive parity); different definitions can
  conflict, and the right one depends on the use case and legal context.
- TF-IDF is a bag-of-words representation and does not capture semantic
  meaning the way embeddings from a transformer model would.

**Possible extensions**
- Swap TF-IDF for sentence embeddings (e.g. `sentence-transformers`) to capture semantic similarity.
- Add equalized-odds and predictive-parity checks alongside demographic parity.
- Add a bias-mitigation step (e.g. reweighing) and compare fairness/performance trade-offs before vs. after.
- Wrap the trained pipeline in a small API (FastAPI/Flask) for interactive scoring.
""")

nb["cells"] = cells

with open("notebook/Fair_Resume_Job_Matcher.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written to notebook/Fair_Resume_Job_Matcher.ipynb")
