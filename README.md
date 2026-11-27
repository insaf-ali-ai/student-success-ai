# Student Success Early-Warning System

**Designed and developed by Insaf.**

A production-style machine-learning application that predicts, week by week, which university students are at risk of
**failing or withdrawing**, explains *why*, suggests what staff can do, and can score a whole class from a CSV file.
The interface is available in **English, Urdu (اردو) and Sindhi (سنڌي)**.

Trained on the **Open University Learning Analytics Dataset (OULAD)**: 32,593 students, 22 course presentations and
10.6 million LMS click records.

---

## 1. Quick start

**Windows:** double-click `run_windows.bat` (first run installs the requirements, then opens the app).
**macOS / Linux:** run `./run_mac_linux.sh`.

Manual start:

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use **Python 3.11 to 3.13** (recommended). The app opens at http://localhost:8501.

### شروع کرنے کا طریقہ (اردو)
`run_windows.bat` پر ڈبل کلک کریں۔ پہلی بار ضروری لائبریریاں خود انسٹال ہوں گی، پھر براؤزر میں ایپ کھل جائے گی۔
زبان بدلنے کے لیے سائیڈ بار میں "اردو" منتخب کریں۔

### شروعات ڪرڻ جو طريقو (سنڌي)
`run_windows.bat` تي ڊبل ڪلڪ ڪريو. پهريون ڀيرو ضروري لائبريريون پاڻمرادو انسٽال ٿينديون، پوءِ برائوزر ۾ ايپ کلندي.
ٻولي مٽائڻ لاءِ سائڊ بار ۾ "سنڌي" چونڊيو.

---

## 2. What the product does

| Tab | Purpose |
|---|---|
| **Student** | Enter one student's data and get a calibrated risk, the likely outcome mix, the reasons behind the score, recommended actions and a what-if analysis. |
| **Class (CSV)** | Upload a whole class. You get a priority list, risk distribution, downloadable results, a **data-compatibility (drift) check** and, if the file contains `final_result`, a back-test against real outcomes. |
| **Overview** | Dashboard of open, high-risk and overdue intervention cases, with the students who need attention first. |
| **Cases** | Real-world workflow: create intervention cases for at-risk students, assign an advisor, set a due date, add notes, track status and see the activity log of each case. |
| **History** | Local audit trail (SQLite) of saved predictions, with filters and export. |
| **Model performance** | Out-of-time accuracy, calibration, ROC, feature importance and model comparison for every week. |
| **Responsible AI** | Intended use, limitations and a **fairness audit** by group. |
| **Guide** | How to use it and the data dictionary. |

**Sign-in and roles (optional):** run `python scripts/create_user.py alice --role advisor`. Roles are *admin*, *advisor*
and *viewer* (read-only). Passwords are stored as salted PBKDF2 hashes and every login, case and update is written to an audit
log. Alternatively set a shared `APP_PASSWORD`.

**Printable report:** after scoring a class, download an HTML report and use *Print, Save as PDF*.
**Click a student** in the priority list to see the reasons and recommended actions, then create a case with one click.

**REST API** for other systems: `python -m uvicorn api:app --port 8000` then open http://localhost:8000/docs
(`pip install -r requirements-api.txt`; optional `API_KEY` header protection).

---

## 3. How it works

1. **Point-in-time features.** For a chosen week *W*, each student's features use **only events up to day 7×W**, and only
   students still enrolled on that day are included. This mirrors what a university really knows on that day and prevents
   data leakage (see `tests/test_leakage.py`).
2. **Two model tiers, chosen automatically per student.**
   - **Core model (13 portable inputs)** that any university can compute: profile (previous attempts, credits, prior education,
     registration timing), LMS engagement (total clicks, active days, last 14 days, previous 14 days, days since last activity)
     and assessments (due, submitted, average score, late).
   - **Advanced model (27 inputs)** that adds 14 richer signals: clicks in the last 7 days, first-activity day, active weeks,
     longest inactivity gap, weekly irregularity, clicks by type (forum, content, quiz, home), weighted/last/lowest score,
     weight of missed assessments and average lateness.
   If a row contains every advanced column the advanced model is used for it; otherwise the core model is used.
   Eleven derived features (ratios, shares, trends) are computed centrally in `student_success/features.py`, so training and
   scoring can never disagree.
3. **One pair of models per checkpoint week** (0, 4, 8, 12, 16, 20, 26, 30, 32). Candidates are Logistic Regression,
   HistGradientBoosting, Extra Trees and a **soft-voting ensemble** of the three (optionally LightGBM). Each is tuned with
   randomised search and **grouped cross-validation by student**, the best is chosen by cross-validated AUC, and it is then
   **calibrated** (isotonic regression) so that "70%" really means about 70%.
4. **Out-of-time evaluation.** The newest presentation (2014J) is never used for training, and every
   student who appears in it is removed from the training data.
5. **Outcome mix.** A second model estimates Distinction / Pass / Fail / Withdrawn and is rescaled to agree with the
   calibrated risk.
6. **Explanations** compare each input with a typical successful student and report the change in risk in percentage points.

### Measured performance on the hold-out presentation (never used for training)

| Week | Core accuracy | Core AUC | Advanced accuracy | Advanced AUC | Advanced balanced accuracy | At-risk found in top 20% (advanced) |
|---|---|---|---|---|---|---|
| 0 | 64.9% | 0.704 | 65.0% | 0.704 | 65.0% | 31% |
| 4 | 69.1% | 0.735 | 69.2% | 0.747 | 68.3% | 35% |
| 8 | 73.2% | 0.796 | 75.5% | 0.810 | 72.9% | 43% |
| 12 | 75.1% | 0.812 | 77.0% | 0.834 | 74.9% | 46% |
| 16 | 79.1% | 0.853 | 80.7% | 0.869 | 77.9% | 51% |
| 20 | 81.1% | 0.879 | 83.0% | 0.886 | 79.5% | 56% |
| 26 | 86.2% | 0.915 | 86.8% | 0.921 | 82.9% | 63% |
| 30 | 88.6% | 0.935 | 89.5% | 0.939 | 84.5% | 66% |
| 32 | 89.0% | 0.943 | 90.3% | 0.948 | 86.2% | 68% |

**About "90% accuracy".** Accuracy is limited by how much information exists at each point in the course. Week 0 or 4
cannot be 90% accurate for any honest model, because students have not yet behaved. Accuracy rises steadily and the
advanced model passes **90% at week 32** (about 3 weeks before the end of the shortest course). In this data 72% of students
at week 32 succeed, so always compare with that baseline; balanced accuracy and AUC are given for that reason.
Results above 90% in the early weeks are almost always caused by data leakage or a random (not out-of-time) split, and this
project deliberately avoids both. Early weeks (0 to 8) are for light-touch outreach, not decisions.

---|---|---|---|---|---|---|
| 0 | 10,363 | 0.702 | 0.670 | 31% | 1.5x | 0.219 |
| 4 | 9,216 | 0.735 | 0.652 | 33% | 1.6x | 0.212 |
| 8 | 8,879 | 0.791 | 0.725 | 38% | 1.9x | 0.183 |
| 12 | 8,568 | 0.812 | 0.742 | 40% | 2.0x | 0.176 |
| 16 | 8,319 | 0.853 | 0.790 | 48% | 2.4x | 0.146 |
| 20 | 8,105 | 0.876 | 0.822 | 53% | 2.6x | 0.129 |
| 26 | 7,716 | 0.914 | 0.861 | 61% | 3.0x | 0.098 |

Accuracy rises as the course progresses, which is what an early-warning system should do. Early weeks (0 and 4) carry
limited information; use them for light-touch outreach, not for decisions.

---

## 4. Using it at another university

OULAD comes from a UK distance-learning university, so **do not assume the scores transfer unchanged.**
The app helps you check this:

- Upload your class CSV (use the template; blank advanced columns simply fall back to the core model). The **data-compatibility check** reports how far each input differs from the
  training data.
- If your file includes `final_result` (Fail/Withdrawn/Pass/Distinction), the app **back-tests** the model on your data.
- For best accuracy, **retrain on your own historical data** with the same 13 columns plus `final_result`, `week`,
  `code_presentation` and `id_student`:

```
python scripts/train_model.py            # retrains from data/processed/checkpoint_features.csv.gz
python scripts/train_model.py --raw "path/to/open"   # rebuilds features from the raw OULAD files first
```

To retrain on your own data, create a file with the same columns as `data/processed/checkpoint_features.csv.gz`
(one row per student per checkpoint week; the 14 advanced columns are optional but enable the advanced model) and replace it. Re-run the tests with `python -m pytest`.

---

## 5. Responsible-AI notes (please read)

- **Intended use:** support staff in offering timely help. A score is a probability, **not a verdict**. Do not use it alone
  to grade, discipline or exclude a student.
- Gender, disability, age band, deprivation index (IMD) and region are **not model inputs**. They are used only to audit
  differences in error rates (`Responsible AI` tab, `reports/MODEL_CARD.md`).
- **Audit finding to review before deployment (week 8, hold-out set):** the false-positive rate for women (27%) is higher than
  for men (14%), and rates also vary by region, deprivation band and prior education. Some of this reflects different base rates
  between groups and different course mixes, but it should be examined and, where appropriate, mitigated by your own review
  process. Prior education level is a model input and is also audited.
- Predictions describe statistical patterns, not causes. What-if results are model estimates.
- Urdu and Sindhi interface text was written carefully, but **should be reviewed by a native speaker** before public release.

---

## 6. Deployment

**Streamlit Community Cloud (free):** push this folder to a GitHub repository, open https://share.streamlit.io, choose the
repository and `app.py`. Choose Python 3.12 in Advanced settings. The prediction history database is not permanent on free hosting.

**Docker:** `docker build -t student-success .` then `docker run -p 8501:8501 student-success`.

**Hugging Face Spaces:** create a Streamlit Space and upload the folder.

If the hosting environment has a different scikit-learn version, the app shows a warning; run
`python scripts/train_model.py` there to rebuild the models (about 2 minutes).

---

## 7. Project layout

```
app.py                      Streamlit application (English / Urdu / Sindhi)
api.py                      REST API (FastAPI)
DEPLOY.md                   Step-by-step online deployment
docker-compose.yml, Dockerfile, .github/workflows/ci.yml
student_success/
  config.py                 Branding, paths, checkpoints, risk policy
  features.py               Feature schema, derived features, input validation
  data.py                   Leakage-safe point-in-time feature builder (OULAD)
  training.py               Tuning, calibration, evaluation, fairness, drift references
  engine.py                 Scoring, explanations, what-if, advice, drift, back-test
  i18n.py                   Interface text in 3 languages
  history.py, cases.py      Prediction history; intervention cases and audit log (SQLite)
  auth.py, report.py        Roles and sign-in; printable report
  reporting.py, ui.py       Model card / styling
scripts/                    build_dataset.py, train_model.py, score_csv.py, make_sample_data.py
models/                     Trained models + metadata.json (metrics, fairness, drift references)
data/processed/             Point-in-time feature table (from OULAD)
sample_data/                CSV template and a 300-student demo class
reports/                    MODEL_CARD.md, metrics_by_week.csv, performance.png
tests/                      33 automated tests (model, leakage, API, cases, auth, 3-language UI)
```

Command-line scoring: `python scripts/score_csv.py class.csv scores.csv --week 12`

---

## 8. Troubleshooting

- **`pip` fails with "file is being used by another process" (Windows):** run the install command again, or temporarily
  pause antivirus real-time scanning.
- **Python 3.14 or newer:** some libraries may not have wheels yet. Install Python 3.12 or 3.13.
- **"Could not load week_XX.joblib":** scikit-learn version mismatch. Run `python scripts/train_model.py`.

---

## 9. Credit and licence

Software © 2026 Insaf, MIT licence (see `LICENSE`; change it if you prefer another).

Data: Kuzilek, J., Hlosta, M., Zdrahal, Z. (2017). Open University Learning Analytics dataset. Scientific Data 4, 170171. Licensed CC BY 4.0.
Please cite it if you publish results.
