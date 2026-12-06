# Priority 1 implementation notes

This branch keeps the live calibrated model unchanged while adding a separate,
question-aware candidate workflow and stricter content validation.

## 1. Question-aware misconception diagnosis

The current production model receives answer text only. The new
`context_features.py` serializes three existing labelled fields: concept,
question, and student answer. `train_contextual.py` and
`train_contextual_dl.py` train candidates with this input.

Previous attempts are intentionally not included as model features yet. The
current labelled dataset does not provide a reliable, row-aligned history
feature. A history-based model needs time-aware, student-grouped evaluation.

Run:
- `python train_contextual.py`
- `python train_contextual_dl.py` (requires `requirements-dl.txt`)

The scripts write candidate metrics and artifacts under `results/contextual/`.
They do not overwrite `results/diagnostic_model.joblib` or the threshold.
The contextual model must be calibrated and safety-evaluated before promotion.

## 2. Dataset and taxonomy

The active `data/misconceptions.csv` contains 696 rows, 8 concepts, 10 labels
(including `correct`), and 270 `base_id` groups. Its sources include
handwritten, generated_reviewed, and augmented examples. Provenance labels do
not prove that examples are genuine classroom submissions.

The separate `research_v0_3` dataset contains 6,600 procedural synthetic
responses, 160 questions, 12 misconception labels, and 4 concepts. These are
pending human review, are not classroom observations, and remain separate from
the live model data.

`data/taxonomy_review_template.csv` records candidate concept areas for
subject-matter review. It deliberately contains no invented misconception
definitions or training labels. A new label needs a precise definition,
correct understanding, positive/negative/borderline examples, boundary rules,
confusable categories, evidence requirements, remediation reference, source,
reviewer, and review date before it can enter a training taxonomy.

Prioritize teacher-labelled examples and coverage of each concept/label over
synthetic row count. Keep response provenance and `base_id` grouping; use
question-disjoint evaluation to measure transfer to unseen questions.

## 3. Existing ML vs DL benchmark

The checked-in answer-only results in `results/ml_benchmark.csv` and
`results/dl_benchmark.csv` report:

| Model | Validation Macro-F1 | Test Accuracy | Test Macro-F1 | Unseen-question Accuracy | Unseen-question Macro-F1 |
|---|---:|---:|---:|---:|---:|
| LinearSVC | 0.834 | 0.842 | 0.849 | 0.759 | 0.733 |
| Logistic Regression | 0.822 | 0.827 | 0.837 | 0.753 | 0.727 |
| Random Forest | 0.695 | 0.741 | 0.750 | 0.611 | 0.618 |
| Decision Tree | 0.494 | 0.647 | 0.643 | 0.563 | 0.511 |
| CNN | 0.825 | 0.741 | 0.776 | not reported | not reported |
| BiLSTM | 0.719 | 0.597 | 0.599 | not reported | not reported |

These are existing offline results on the active dataset, not fresh runs of
the contextual models and not evidence of live classroom performance. They
support retaining LinearSVC as the current baseline; CNN is the strongest
checked-in DL baseline but its test Macro-F1 is below LinearSVC.

The contextual scripts use the same group-aware split, explicit class list,
validation selection, and held-out test metrics. The DL vectorizer is adapted
on training data only. Compare the new CSVs after running both scripts.
Do not select a model using test metrics. Report Accuracy, Macro-F1,
per-class precision/recall/F1, confusion matrices, and unseen-question results.

## 4. Generated questions and answer keys

`question_validation.py` provides deterministic checks for JSON payload
shape, required IDs/concepts/prompts/answer keys, unresolved placeholders,
question type, MCQ option count and distinctness, correct-option existence,
answer-key alignment, written-question field consistency, and duplicate IDs
or prompts.

The checks are applied to teacher-reviewed question-bank metadata in
`question_bank.py`. They are structural gates, not semantic proof that a
question is pedagogically correct or that its difficulty is appropriate.
Generated candidates remain `pending_teacher_review`. A teacher/SME must
approve concept alignment, ambiguity, difficulty, answer-key correctness,
and written-answer rubric coverage before a question is added to the live bank.

## Remaining work before production promotion

- Connect the structural validator to the actual Bedrock question-generation
  call path before any generated content is displayed to students.
- Add semantic validation for concept alignment, ambiguity, difficulty, and
  written-answer rubric coverage, with human review as the final gate.
- Run both contextual training scripts and inspect their produced metrics.
- Calibrate the selected contextual model, re-run the confidence/abstention
  safety checks, and update the production inference path only after review.
- Collect consented, anonymized, teacher-labelled student answers for a more
  credible external evaluation.
