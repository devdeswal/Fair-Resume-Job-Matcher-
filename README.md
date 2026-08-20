# Fair Resume-Job Matcher

A machine learning pipeline that classifies candidate-job fit from resume and
job-description text — with a built-in **fairness evaluation** to check for
demographic bias in the model's predictions.

**Stack:** Python · Pandas · NumPy · scikit-learn · Jupyter Notebook · Git

## What this project does

- **Data processing:** builds a clean, structured dataset of paired resumes
  and job descriptions using Pandas and NumPy.
- **Feature engineering:** converts resume/job text into TF-IDF vectors
  (`scikit-learn`'s `TfidfVectorizer`) for model input.
- **Model training & evaluation:** trains and compares two classifiers —
  **Logistic Regression** and a **Neural Network (MLP)** — and evaluates
  them with accuracy, precision, and recall.
- **AI Ethics / Responsible AI:** runs a **demographic parity** fairness
  check across candidate groups to detect potential bias in model
  predictions, applying the "80% rule" rule-of-thumb used in fairness audits.
- **Reproducibility:** the full workflow is documented step-by-step in a
  single executed Jupyter notebook, with the project version-controlled in Git.

## Why synthetic data?

Real resumes are sensitive personal data and shouldn't be published in a
public portfolio project. Instead, `src/generate_data.py` programmatically
generates realistic resume/job-description text pairs across six roles
(Data Analyst, Software Engineer, ML Engineer, Product Manager, UX Designer,
DevOps Engineer), each tagged with a synthetic demographic `group` (`A`/`B`)
standing in for a protected attribute. The generator intentionally injects a
small, documented amount of group-correlated label noise so the fairness
check in the notebook has a genuine, non-trivial gap to detect — mirroring
how historical bias creeps into real-world hiring data.

## Project structure

```
fair-resume-job-matcher/
├── data/
│   └── resume_job_dataset.csv        # generated synthetic dataset
├── notebook/
│   └── Fair_Resume_Job_Matcher.ipynb # full pipeline, executed with outputs
├── src/
│   └── generate_data.py              # synthetic data generator
├── build_notebook.py                 # builds the notebook programmatically
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting started

1. Clone the repo and create a virtual environment:
   ```bash
   git clone <your-repo-url>
   cd fair-resume-job-matcher
   python3 -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. (Optional) Regenerate the dataset:
   ```bash
   python src/generate_data.py
   ```

3. Launch the notebook:
   ```bash
   jupyter notebook notebook/Fair_Resume_Job_Matcher.ipynb
   ```
   The notebook is already executed and saved with outputs, so you can also
   just open and read it directly on GitHub without running anything.

## Results (from the included run)

| Model                | Accuracy | Precision | Recall | F1    |
|-----------------------|----------|-----------|--------|-------|
| Logistic Regression   | ~0.69    | ~0.65     | ~0.70  | ~0.68 |
| MLP (Neural Network)  | ~0.76    | ~0.77     | ~0.68  | ~0.72 |

**Fairness check (demographic parity):** the Logistic Regression model's
predicted "fit" rate differs noticeably between groups A and B and falls
below the 80% rule threshold, flagging potential bias, while the MLP's
selection rates are much closer together and pass the threshold — a useful
illustration of why fairness needs to be measured per-model, not assumed.
Exact numbers are in the notebook (re-running with a different random seed
will shift them slightly).

## Limitations & next steps

- Dataset is synthetic; a production system needs real, consented,
  anonymized data and a validated ground-truth "fit" label.
- Demographic parity is one of several fairness definitions (others include
  equalized odds and predictive parity) — they can conflict, and the right
  choice depends on context and applicable law.
- TF-IDF is a bag-of-words representation; swapping in sentence embeddings
  (e.g. `sentence-transformers`) could better capture semantic similarity.
- Natural extensions: bias-mitigation techniques (reweighing, fairness
  constraints), additional fairness metrics, and wrapping the pipeline in a
  small API for interactive scoring.

## License

MIT — feel free to reuse and adapt for your own portfolio.
