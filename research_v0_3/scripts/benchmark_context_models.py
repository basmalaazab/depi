"""Context-aware misconception benchmark for research_v0_3.

Compares answer-only, question+answer, and question+concept+answer inputs on the
existing question-grouped train/validation/unseen-question test split.

The test split is evaluated only after fitting on train and selecting via validation.
All reported metrics describe the current dataset labels; inspect review_status and
response_origin before interpreting them as student-performance evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_union import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SPLITS = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test": "test_unseen_questions.csv",
}
INPUTS = {
    "answer_only": "student_answer",
    "question_answer": "input_question_answer",
    "question_concept_answer": "input_question_concept_answer",
}
SEED = 42


def load_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"student_answer", "primary_misconception_id", "diagnosis_status"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    # Keep only responses with an explicit primary label in the declared taxonomy.
    frame = frame[
        frame["primary_misconception_id"].notna()
        & frame["primary_misconception_id"].astype(str).str.strip().ne("")
        & frame["diagnosis_status"].astype(str).eq("diagnosed_single")
    ].copy()
    return frame.reset_index(drop=True)


def make_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=50000)),
    ])


def model_factories():
    return {
        "LogisticRegression": lambda: Pipeline([
            ("tfidf", make_vectorizer()),
            ("model", LogisticRegression(max_iter=2500, class_weight="balanced", C=3.0, random_state=SEED)),
        ]),
        "LinearSVC": lambda: Pipeline([
            ("tfidf", make_vectorizer()),
            ("model", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED)),
        ]),
        "RandomForest": lambda: Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)),
            ("model", RandomForestClassifier(
                n_estimators=400, class_weight="balanced_subsample",
                random_state=SEED, n_jobs=-1, min_samples_leaf=2,
            )),
        ]),
    }


def evaluate(y_true, y_pred, labels):
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": report[label]["support"],
            }
            for label in labels
        },
    }


def run_dl(train_text, y_train, val_text, y_val, test_text, y_test, labels, output_dir, feature_name):
    """Optional CNN/BiLSTM comparison. TensorFlow is imported only when requested."""
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight

    tf.keras.utils.set_random_seed(SEED)
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=12000, output_sequence_length=160, standardize="lower_and_strip_punctuation"
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(train_text).batch(128))
    x_train = vectorizer(tf.constant(train_text)).numpy()
    x_val = vectorizer(tf.constant(val_text)).numpy()
    x_test = vectorizer(tf.constant(test_text)).numpy()
    label_to_id = {label: index for index, label in enumerate(labels)}
    yt = np.asarray([label_to_id[x] for x in y_train])
    yv = np.asarray([label_to_id[x] for x in y_val])
    ytest = np.asarray([label_to_id[x] for x in y_test])
    weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=yt)
    class_weights = dict(enumerate(weights))
    results = []
    for kind in ("CNN", "BiLSTM"):
        inputs = tf.keras.Input(shape=(160,), dtype="int64")
        x = tf.keras.layers.Embedding(12000, 96, mask_zero=(kind == "BiLSTM"))(inputs)
        if kind == "CNN":
            x = tf.keras.layers.Conv1D(128, 3, activation="relu")(x)
            x = tf.keras.layers.GlobalMaxPooling1D()(x)
        else:
            x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(48))(x)
        x = tf.keras.layers.Dropout(0.35)(x)
        outputs = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
            loss="sparse_categorical_crossentropy", metrics=["accuracy"],
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        ]
        model.fit(
            x_train, yt, validation_data=(x_val, yv), epochs=12, batch_size=64,
            class_weight=class_weights, callbacks=callbacks, verbose=0,
        )
        val_pred = np.asarray(model.predict(x_val, verbose=0)).argmax(axis=1)
        test_pred = np.asarray(model.predict(x_test, verbose=0)).argmax(axis=1)
        results.append({
            "feature_set": feature_name, "model": kind,
            "validation": evaluate(y_val, [labels[i] for i in val_pred], labels),
            "test_unseen_questions": evaluate(y_test, [labels[i] for i in test_pred], labels),
        })
        model.save(output_dir / f"{feature_name}_{kind.lower()}.keras")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("research_v0_3/data/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/context_benchmark"))
    parser.add_argument("--include-dl", action="store_true", help="Run optional TensorFlow CNN and BiLSTM models.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = {name: load_split(args.data_dir / filename) for name, filename in SPLITS.items()}
    labels = sorted(set(frames["train"].primary_misconception_id) &
                    set(frames["validation"].primary_misconception_id) &
                    set(frames["test"].primary_misconception_id))
    if len(labels) < 2:
        raise ValueError("Need at least two shared misconception classes across all three splits.")

    results = []
    for feature_name, column in INPUTS.items():
        for split_name, frame in frames.items():
            if column not in frame:
                raise ValueError(f"{SPLITS[split_name]} is missing context field {column!r}")
            frame[column] = frame[column].fillna("").astype(str)
            if frame[column].str.strip().eq("").any():
                raise ValueError(f"{column} contains empty values in {split_name}; rebuild input fields first.")
        train, val, test = (frames[k] for k in ("train", "validation", "test"))
        x_train, y_train = train[column], train.primary_misconception_id.astype(str)
        x_val, y_val = val[column], val.primary_misconception_id.astype(str)
        x_test, y_test = test[column], test.primary_misconception_id.astype(str)
        for model_name, factory in model_factories().items():
            model = factory()
            model.fit(x_train, y_train)
            val_pred = model.predict(x_val)
            test_pred = model.predict(x_test)
            results.append({
                "feature_set": feature_name, "input_column": column, "model": model_name,
                "validation": evaluate(y_val, val_pred, labels),
                "test_unseen_questions": evaluate(y_test, test_pred, labels),
                "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
                "classes": labels,
            })
            model_path = args.output_dir / f"{feature_name}_{model_name.lower()}.joblib"
            import joblib
            joblib.dump(model, model_path)

        if args.include_dl:
            try:
                results.extend(run_dl(
                    x_train.tolist(), y_train.tolist(), x_val.tolist(), y_val.tolist(),
                    x_test.tolist(), y_test.tolist(), labels, args.output_dir, feature_name,
                ))
            except ImportError as exc:
                results.append({"feature_set": feature_name, "model": "DL_UNAVAILABLE", "reason": str(exc)})

    payload = {
        "dataset_version": "0.3.0",
        "evaluation_protocol": "question_grouped train/validation; test_unseen_questions held out",
        "warning": "Current v0.3 responses are synthetic and pending human review; these are research-prototype metrics, not real-student validation.",
        "labels": labels,
        "results": results,
    }
    (args.output_dir / "context_benchmark.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    flat = []
    for item in results:
        if "validation" in item:
            flat.append({
                "feature_set": item["feature_set"], "model": item["model"],
                "validation_macro_f1": item["validation"]["macro_f1"],
                "test_macro_f1_unseen_questions": item["test_unseen_questions"]["macro_f1"],
                "test_balanced_accuracy": item["test_unseen_questions"]["balanced_accuracy"],
            })
    pd.DataFrame(flat).sort_values(
        ["validation_macro_f1", "test_macro_f1_unseen_questions"], ascending=False
    ).to_csv(args.output_dir / "context_benchmark_summary.csv", index=False)
    print(f"Saved benchmark to {args.output_dir}")


if __name__ == "__main__":
    main()
