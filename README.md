# Adaptive Tutor AI

An adaptive learning prototype for diagnosing machine-learning misconceptions, giving cautious feedback, and choosing follow-up practice. The repository contains a local Streamlit demo, the current calibrated LinearSVC model, an explainable rule-based adaptive layer, an optional Lambda/DynamoDB API scaffold, and a separately preserved synthetic research dataset.

> **Project status:** The local demo and test suite are implemented. AWS/SageMaker files are deployment preparation only: no AWS resources have been deployed, and the current Streamlit app is not connected to the AWS API. Read [AWS and SageMaker deployment notes](AWS_SAGEMAKER_DEPLOYMENT.md) and [AWS integration notes](AWS_INTEGRATION.md) before using those files.

## What is included

- **Student dashboard:** select a practice question or enter one, submit an answer, and see the existing model's prediction, confidence, hint, and next activity. An answer sent for review does not show a model diagnosis to the student.
- **Teacher dashboard:** review low-confidence answers, choose a human final label, and save feedback linked to the learner's attempt.
- **Dataset lab:** inspect the separate v0.3 synthetic research data without using it in the active model.
- **Student model choice:** Gemini is the default option on the Student page, with automatic LinearSVC fallback. Students can choose LinearSVC directly for the regular saved-answer workflow.
- **Diagnostic model:** the existing scikit-learn 1.8.0 calibrated LinearSVC artifact and its confidence policy. The model has not been replaced or retrained as part of this merge.
- **Adaptive policy:** simple, explainable rules based on recorded evidence and the available question bank. This is not a validated knowledge-tracing model.
- **AWS preparation:** a Lambda container/API template, DynamoDB adapters, and a custom SageMaker inference container and template.

Gemini is optional; it requires its extra dependencies and a local API key. In the Student page, checking the synthetic/anonymized confirmation is the explicit opt-in. Non-UI integrations also require the synthetic-only environment flags. If the primary Gemini model returns 503, the app tries `gemini-3.5-flash-lite` once; if Gemini remains unavailable, it falls back to LinearSVC. The direct LinearSVC option remains available at all times. Bedrock hint support is also disabled by default; the demo uses static hints unless an operator explicitly enables the adapter.

## How the active demo works

1. The student chooses a question from the current question bank or writes a custom question, then submits an answer.
2. The question and answer are saved to the learner history. **The currently deployed classifier receives answer text only**; the question-aware training scripts are research candidates and are not promoted to the live inference path.
3. A vocabulary and explicit-uncertainty guard sends obvious out-of-domain or uncertain answers to review. This is a limited input check, not a semantic check that the answer addresses the question.
4. The calibrated model and fixed threshold policy return one of three outcomes:
   - `accept_correct`: confident prediction that the answer is correct;
   - `misconception_hint`: confident prediction of one of the listed misconceptions, with a static hint;
   - `needs_review`: the model withholds diagnosis and stores the answer for a teacher.
5. Automatic accepted answers add positive mastery evidence; automatic misconception hints add negative evidence. A pending review does not change mastery. A teacher's saved label is used after review; it does not retrain the classifier.
6. The rule-based adaptive policy selects practice from the current bank. The existing question IDs are not teacher-rated for difficulty, so the app does not claim easier/harder activities from those ratings.

The confidence threshold is `0.65` in `results/threshold.json`; the same file lists the ten output classes. Do not edit the threshold or model files independently without rerunning the documented evaluation pipeline.

## Current implementation versus the project brief

The project PDF describes a larger target system. This repository is a working prototype, and the table below distinguishes implemented features from future work.

| Project area | Current state |
|---|---|
| Student experience | Local Streamlit student page, current question bank, prediction feedback, and attempt history. No account login. |
| Misconception diagnosis | Existing 10-class calibrated LinearSVC; answer text only. It does not consume question context, topic metadata, or interaction-history features. |
| Teacher review | Local review queue for `needs_review`; teacher can label and leave feedback. The page has no authentication. |
| Learner model | Simple evidence score and rule-based next-activity selection; not a validated mastery measurement. |
| Question bank | 18 existing prompts over 8 concepts; reviewed difficulty metadata is not currently available for this bank. |
| Model comparison | Classical ML and optional DL benchmark scripts are included. The active demo still uses the saved LinearSVC artifact. |
| Bedrock and generated content | Bedrock hints are optional and off by default; responses receive basic format checks and fall back to static hints on provider failure or invalid output, but are not semantically safety-validated. Opt-in written/MCQ question drafts receive deterministic structural checks and an optional semantic review, stay out of the student bank pending teacher approval, and are revalidated when approved. MCQ answer keys must match their selected options. No separate generated-explanation workflow or live Bedrock verification is included. |
| AWS backend | Three IAM-protected API routes, Lambda container, DynamoDB templates, and optional SageMaker scoring are prepared. They have not been deployed or live-tested. |
| Full proposed API | The PDF's student/profile, next-question, attempt, diagnosis, intervention, and progress endpoints are not all present. Current API routes are listed below. |
| AWS data/analytics services | S3 upload is a deployment step using an existing bucket. Glue and Athena integration are not implemented. |
| Evaluation | Offline held-out model metrics are available. Live classroom accuracy, mastery improvement, latency under load, A/B tests, and a fresh student-held-out evaluation are not available. |

## Data and evaluation

### Active model data

`data/misconceptions.csv` contains **696 rows**, 8 concepts, 10 labels (the `correct` class plus nine misconception labels), and 270 `base_id` groups. The `source` column contains `handwritten`, `generated_reviewed`, and `augmented` records. Those provenance values do not by themselves establish that the rows are genuine classroom submissions; do not describe these metrics as validated real-student performance.

The active question bank contains **18 distinct prompts** across the 8 concepts. The PDF's broader MVP target of 25-40 concepts and several hundred carefully reviewed student responses is not met by this bank alone.

### Offline held-out results

The checked-in `results/decision_layer_test.csv` and `results/per_class_report_test.csv` report **139 held-out test answers** from the active dataset. The decision layer was selected on validation data with the documented error constraints. Current saved figures are:

| Evaluation | Baseline | Confidence decision layer |
|---|---:|---:|
| Automatic coverage | 100.0% | 62.6% |
| Sent to review | 0.0% | 37.4% |
| False positives on correct answers | 25.0% | 3.3% |
| False negatives on misconception answers | 3.8% | 0.0% |
| Automatic error rate | 15.8% | 2.3% |

The reduced errors come with lower automatic coverage because uncertain answers are withheld for a teacher. These are saved offline test results, not live classroom accuracy. The split and results have been inspected during development; treat them as a prototype estimate, not a fresh independent evaluation.

### Separate v0.3 research data

`research_v0_3/` preserves **6,600 procedural synthetic responses**, 160 questions, and 12 misconception labels across four concepts. They are marked pending human review, remain separate from the active dataset, and are not used by the demo model or its metrics. Candidate model artifacts in that folder use a separate environment/version and are for research only. See [`research_v0_3/README_MERGED.md`](research_v0_3/README_MERGED.md) and its dataset cards, audit reports, and labeling guides.

## Run locally on Windows

Use Python 3.11 for parity with the AWS containers and the saved model's scikit-learn pin. Install Python from [python.org](https://www.python.org/downloads/windows/) and make sure `python.exe` is on PATH. Open PowerShell in the project root:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Streamlit prints the local URL, normally `http://localhost:8501`. The sidebar has three pages: Student, Teacher, and Dataset lab. Gemini is an option inside Student, not a separate page. To stop the server, press `Ctrl+C` in that PowerShell window.

If PowerShell says `python` is not recognized, install Python 3.11 with the PATH option enabled, then open a new PowerShell window. The project instructions do not require the optional `py` launcher.

### Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite covers the active decision policy, Streamlit pages, end-to-end adaptive learning state transitions, review storage, adaptive rules, input guard, data intake validator, generated-question validation and teacher approval, Gemini integration contracts, model failover, and LinearSVC fallback (using a fake Gemini provider), Lambda handlers, DynamoDB behavior using Moto, and SageMaker request/response handling. For the latest full-suite and artifact-verification results, see [Priority 2 data-quality report](PRIORITY_2_DATA_QUALITY.md). Gemini tests use a fake provider; they do not verify a live Google API key or live Gemini request.

### Optional deep-learning benchmark

TensorFlow is intentionally excluded from the normal application/test installation. Install it only when running the CNN/BiLSTM benchmark:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dl.txt
.\.venv\Scripts\python.exe train_dl.py
```

This benchmark writes to `results/dl_benchmark.csv`; it does not change the active calibrated model.

### Gemini option in the Student dashboard

This is the functional integration of the Gemini assessor contributed with the
companion project. It reuses that project's Gemini semantic assessor and draft evidence
contracts against its own synthetic question bank. It does not alter active
LinearSVC predictions or mastery evidence. Gemini self-confidence is
uncalibrated; misconception candidates remain pending human/SME review. The
research dataset and contracts are synthetic drafts, not approved classroom
content.

Install the optional dependencies:

```powershell
python -m pip install -r requirements-gemini.txt
```

Create `.streamlit\secrets.toml` locally (it is ignored by Git and excluded
from Docker build context):

```toml
GEMINI_API_KEY = "your-key"
GEMINI_MODEL = "gemini-3.1-flash-lite"
```

The Student page requires confirmation that the answer is synthetic or
anonymized before it calls Gemini. If you call the integration outside the UI,
enable the synthetic-only shadow flags in the same PowerShell window:

```powershell
$env:GEMINI_SHADOW_MODE = "true"
$env:GEMINI_SYNTHETIC_DATA_ONLY = "true"
```

Run Streamlit normally; the Student dashboard tries Gemini first by default.
Use only
synthetic or anonymized test answers; submitted text is sent to Google's Gemini
API and is not saved. If Gemini is unavailable, the page automatically checks
the answer with LinearSVC. Select **LinearSVC directly** at the top to use the
normal student workflow, which records attempts and supports teacher review.
The Gemini question list uses only the source training split. Automated tests
use a fake provider, not a live Gemini API.

## Teacher-reviewed questions and response labels

### Add questions

1. Copy `data/question_bank_template.csv` to `data/question_bank_reviewed.csv`.
2. Fill each row's prompt, concept, answer key/rubric, source, reviewer, review date, and difficulty from 1 to 5.
3. For MCQ rows, provide a JSON list of 2-6 choices and a correct option letter. Set `difficulty_reviewed=true` only after teacher review.
4. Restart Streamlit so the cached question bank reloads.

Draft or unreviewed rows do not activate. The reviewed file is ignored by Git because it may contain school-owned question material.

### Prepare human-labeled responses

1. Copy `data/labeled_answer_intake_template.csv` to `data/labeled_answer_intake.csv`.
2. Use anonymous response IDs, exact reviewed question IDs/text, response type, teacher-approved labels, source, reviewer, and ISO review date. Do not add names, emails, phone numbers, or other identifiers.
3. Validate and create separate candidate/split files:

```powershell
.\.venv\Scripts\python.exe intake_validator.py data/labeled_answer_intake.csv
```

The validator checks required fields, labels against question concepts, duplicate IDs/answers, matches against current training answers, MCQ choices, common identity patterns, low-content text, pseudonymous reviewer IDs, and generated/synthetic source markers. It holds out whole question IDs within each concept where possible and reports per-concept and per-label support, including labels present only on one side of the split. A concept with fewer than two question IDs cannot contribute an unseen-question holdout; this is reported instead of hidden.

Classifier labels are written to `train_candidate.csv` and `question_holdout.csv`. Generic `incorrect` and `uncertain` teacher outcomes are written separately to `human_only_outcomes.csv` and are never treated as model classes. The split manifest preserves reviewer/date fields, source counts, coverage warnings, and a provenance caveat: these fields are submitter-provided claims and the script cannot independently verify classroom origin, consent, or reviewer identity. Existing output files are protected; use a new `--output-dir` or pass `--overwrite` intentionally. Generated candidate files are ignored by Git, are not merged into the active dataset, and do not trigger model training.

`incorrect` and `uncertain` are human-only teacher outcomes, not additional classifier classes. They are kept in the separate review-only output; the current LinearSVC does not predict them. Intake validation is a data-format and consistency check, not proof that any submission came from a real student or was genuinely reviewed.

## Model and data workflow

Run these scripts only when intentionally regenerating benchmark or model artifacts. `decision_layer.py` trains/calibrates and writes artifacts under `results/`; it can replace the saved active model, so keep a backup and review the resulting metrics before using it.

```powershell
.\.venv\Scripts\python.exe train_ml.py
.\.venv\Scripts\python.exe decision_layer.py
.\.venv\Scripts\python.exe analyze_coverage.py
```

`train_ml.py` compares Logistic Regression, linear SVM, Random Forest, and Decision Tree. `train_dl.py` optionally compares CNN and BiLSTM. The production/demo artifact remains the checked-in calibrated LinearSVC unless the model is deliberately retrained and reviewed.

## AWS and SageMaker

See [AWS integration notes](AWS_INTEGRATION.md) and [AWS/SageMaker deployment steps](AWS_SAGEMAKER_DEPLOYMENT.md). The prepared architecture includes:

- API Gateway REST API with AWS IAM/SigV4 authorization;
- a Python 3.11 Lambda container that bundles the existing model and keeps the decision policy in Lambda;
- DynamoDB review and learner-history tables;
- an optional SageMaker real-time endpoint that returns probabilities for the same model;
- static hints by default; Bedrock remains disabled;
- the Gemini student option, which is not included in the current Lambda/SageMaker serving path.

Current API routes:

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/predict` | Predict, save an attempt, and return a student-safe result/next activity |
| `GET` | `/reviews?status=pending` | List teacher review records |
| `POST` | `/reviews/{review_id}` | Save a teacher label/feedback and link it to learner history |

`Streamlit` currently uses local SQLite and does not call this API. AWS account access, a SageMaker execution role, an existing same-region S3 bucket, ECR, AWS CLI v2, AWS SAM CLI, and a running Docker engine are needed for the documented deployment path. AWS Academy Learner Lab exposes only an allowed subset of services and permissions; confirm that SageMaker, ECR, CloudFormation, IAM actions, Lambda, API Gateway, and DynamoDB are enabled for the course before attempting deployment. Its temporary credentials must not be committed or pasted into source files.

No AWS stack or endpoint has been deployed or live-tested from this repository. The SageMaker Docker image build also needs to be completed in an environment whose Docker network can download its Python dependencies. Real-time endpoint instances incur charges while running; delete the endpoint stack when the experiment is over. The API's caller-supplied demo student ID is not tied to a signed-in student's identity, so this scaffold is not ready for real classroom data without authentication, authorization, privacy review, and operational monitoring.

## Repository map

```text
app_pages/                 Student, Teacher, and Dataset lab pages
aws/                       SAM template, Lambda Dockerfile, packaged prompt bank
aws_lambda/                 API Gateway/Lambda handlers
data/                       Active model dataset and teacher templates
results/                    Active model, threshold, evaluation reports, charts
research_v0_3/              Separate synthetic dataset, audits, reports, candidate artifacts
sagemaker/                  Model packaging, inference server, Dockerfile, CloudFormation template
tests/                      Active project tests
adaptive_engine.py           Three-outcome runtime decision engine
adaptive_policy.py           Explainable next-activity rules
learner_store.py             SQLite/DynamoDB learner history and mastery evidence
review_store.py              SQLite/DynamoDB teacher review queue
intake_validator.py          Teacher-labeled data validation and grouped holdout preparation
streamlit_app.py             Local Streamlit entry point
```

Other key root files include `common.py` (shared text features), `decision_layer.py` (calibration and evaluation),
`demo_support.py` (shared Streamlit services), `question_bank.py`, `aws_integration.py`, and
`sagemaker_client.py`.
- Teacher-reviewed question and answer intake files are ignored because they may contain protected, school-owned, or identifying material.
- Never commit AWS credentials, `.aws` files, `.streamlit/secrets.toml`, real student IDs, or access tokens.
- The local dashboard's student ID is only a demo profile key, not authentication. The API uses IAM for callers but does not bind the supplied learner ID to an authenticated identity.
- This repository currently has no `LICENSE` file. Confirm redistribution rights for the merged code, data, model artifacts, and upstream research snapshot before assigning a public license.


## Priority 1 implementation branch

The branch [priority-1-context-validation](https://github.com/basmalaazab/depi/tree/priority-1-context-validation) adds question-aware research and question-authoring validation without replacing the live model:

- `priority1_experiments.py` compares five classifiers across answer-only, question+answer, concept+answer, and question+concept+answer inputs using identical `base_id`-grouped train/validation/test rows. It writes metrics, per-class reports, confusion matrices, predictions, training times, complexity estimates, unseen-question transfer, and paired group-bootstrap intervals to `results/priority1/`.
- `context_features.py` preserves row alignment and rejects missing selected fields. TF-IDF and neural vocabularies are fitted on training data only.
- `priority1_dataset_audit.py` audits active data and the separate research data. The 6,600-row `research_v0_3` corpus is procedural synthetic data, is pending human review, and is not used in the benchmark.
- `question_generation.py` adds an opt-in Bedrock draft-generation flow in the Teacher dashboard. Deterministic schema, source-answer, key-point, rubric, difficulty, duplicate, and MCQ checks run before a draft enters the local pending-review queue. The semantic check is an additional signal; a named teacher must verify and approve each draft before it enters the reviewed question bank.
- `question_validation.py` rejects malformed or unsupported drafts and leaves generated content pending by default. Automated checks do not prove pedagogical correctness.
- `data/taxonomy_review_template.csv` remains an unfilled SME review workflow. No new labels were invented or added to the live classifier.

Run the complete Priority 1 experiments after installing `requirements-dl.txt`:

```powershell
python priority1_dataset_audit.py
python priority1_experiments.py
python -m pytest -q
python verify_priority1_artifacts.py
```

The older `train_contextual.py` and `train_contextual_dl.py` remain available as separate research candidates. All Priority 1 artifacts are separate from the production model and threshold. [Priority 1 CI](.github/workflows/priority1-ci.yml) runs the complete test suite and saved-artifact verifier on pull requests to `main` and pushes to this branch. Read [PRIORITY_1_FINAL_REPORT.md](PRIORITY_1_FINAL_REPORT.md) for newly executed metrics, dataset audit findings, limitations, and test results; [PRIORITY_1_IMPLEMENTATION.md](PRIORITY_1_IMPLEMENTATION.md) has concise reproduction instructions. The active dataset has project-authored/curated provenance labels, not verified classroom provenance; report these as controlled project-data metrics, not real-student performance.

## Priority 2 data-quality work

The intake validator now keeps the generic teacher outcomes `incorrect` and `uncertain` out of model-class train/holdout files and writes them to `human_only_outcomes.csv`. Its manifest includes per-concept and per-label split support, uncovered-label warnings, source counts, and a provenance caveat. Reviewer identifiers and review dates are retained in the prepared outputs. Existing generated files are not overwritten unless `--overwrite` is explicitly supplied. These checks improve data handling; they do not establish that a response came from a real student, that consent was obtained, or that a reviewer identity is genuine. See [Priority 2 data-quality report](PRIORITY_2_DATA_QUALITY.md) for details and verification results.
