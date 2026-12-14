import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, auc, brier_score_loss, classification_report, confusion_matrix,
    f1_score, fbeta_score, make_scorer, precision_score, recall_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from explanations import build_explainer, explain

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "data.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
DATA_URL = "https://doi.org/10.24432/C5MC89"
TARGET = "Target"
CLASSES = ["Dropout", "Enrolled", "Graduate"]
SEED = 42
TEST_SIZE = 0.20
FOLDS = 5
ARTIFACT_VERSION = 3
VALIDATION_SIZE = 0.20  # Bagian dari 80% non-test.
SHAP_SAMPLE_SIZE = 80
DROPOUT = "Dropout"
BASELINE = "Dummy (kelas mayoritas)"
SEMESTER = "Curricular units 1st sem"

# Label, minimum, maksimum, contoh nilai yang konsisten untuk satu mahasiswa.
FEATURES = {
    "Admission grade": ("Nilai masuk", 0.0, 200.0, 126.0),
    f"{SEMESTER} (enrolled)": ("Unit mata kuliah terdaftar", 0, 26, 6),
    f"{SEMESTER} (approved)": ("Unit mata kuliah lulus", 0, 26, 5),
    f"{SEMESTER} (grade)": ("Rata-rata nilai semester 1", 0.0, 20.0, 12.3),
    "Previous qualification (grade)": ("Nilai pendidikan sebelumnya", 0.0, 200.0, 133.0),
    f"{SEMESTER} (credited)": ("Unit mata kuliah rekognisi kredit", 0, 20, 0),
    f"{SEMESTER} (evaluations)": ("Jumlah evaluasi semester 1", 0, 45, 8),
    f"{SEMESTER} (without evaluations)": ("Unit tanpa evaluasi", 0, 12, 0),
}
FEATURE_SETS = {"Inti": list(FEATURES)[:4], "Lengkap": list(FEATURES)}
METRICS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
    "macro_f1": "Macro F1",
}


def load_data(path=DATA_PATH):
    data = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    data.columns = data.columns.str.strip()
    return data


def split_data(data):
    clean = data.drop_duplicates()
    return train_test_split(clean, test_size=TEST_SIZE, random_state=SEED, stratify=clean[TARGET])


def split_experiment(data):
    development, test = split_data(data)
    training, validation = train_test_split(
        development, test_size=VALIDATION_SIZE, random_state=SEED, stratify=development[TARGET]
    )
    return training, validation, test


def pipeline(model, *, scale=False):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler() if scale else "passthrough"),
        ("model", model),
    ])


def candidates():
    return {
        "SVM": pipeline(SVC(class_weight="balanced", cache_size=128), scale=True),
        "Decision Tree": pipeline(DecisionTreeClassifier(
            class_weight="balanced", min_samples_leaf=10, random_state=SEED
        )),
        "Random Forest": pipeline(RandomForestClassifier(
            n_estimators=200, min_samples_leaf=4, class_weight="balanced", random_state=SEED
        )),
        "Gaussian Naive Bayes": pipeline(GaussianNB()),
        "Regresi logistik": pipeline(LogisticRegression(max_iter=1000), scale=True),
        "Regresi logistik berbobot": pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced"), scale=True
        ),
        "Histogram gradient boosting berbobot": pipeline(HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.07, max_leaf_nodes=15,
            class_weight="balanced", random_state=SEED,
        )),
        BASELINE: pipeline(DummyClassifier(strategy="most_frequent")),
    }


PARAM_GRIDS = {
    "SVM": {"model__C": [0.5, 1.0, 4.0], "model__gamma": ["scale", 0.05]},
    "Decision Tree": {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [5, 10]},
    "Random Forest": {
        "model__max_depth": [10, None], "model__min_samples_leaf": [2, 4, 8],
    },
    "Gaussian Naive Bayes": {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
}

SCORING = {
    "accuracy": "accuracy",
    "macro_precision": make_scorer(precision_score, average="macro", zero_division=0),
    "macro_recall": make_scorer(recall_score, average="macro", zero_division=0),
    "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
}


def aligned_probabilities(estimator, frame):
    probabilities = estimator.predict_proba(frame)
    classes = list(estimator.classes_)
    return pd.DataFrame(probabilities, columns=classes, index=frame.index).loc[:, CLASSES]


def multiclass_roc(actual, probabilities):
    curves = {}
    for name in CLASSES:
        fpr, tpr, _ = roc_curve(actual.eq(name), probabilities[name])
        curves[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc(fpr, tpr))}
    return {
        "per_class": curves,
        "macro_auc": float(np.mean([item["auc"] for item in curves.values()])),
    }


def evaluate(estimator, probability_estimator, test, columns):
    frame = test[columns]
    predicted = estimator.predict(frame)
    actual = test[TARGET]
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_precision": precision_score(actual, predicted, average="macro", zero_division=0),
        "macro_recall": recall_score(actual, predicted, average="macro", zero_division=0),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "per_class": classification_report(
            actual, predicted, labels=CLASSES, output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=CLASSES).tolist(),
        "roc": multiclass_roc(actual, aligned_probabilities(probability_estimator, frame)),
    }


def threshold_metrics(actual, probabilities, cutoff):
    true_dropout = actual.eq(DROPOUT)
    flagged = probabilities.ge(cutoff)
    tn, fp, fn, tp = confusion_matrix(true_dropout, flagged, labels=[False, True]).ravel()
    return {
        "threshold": float(cutoff),
        "precision": precision_score(true_dropout, flagged, zero_division=0),
        "recall": recall_score(true_dropout, flagged, zero_division=0),
        "f2": fbeta_score(true_dropout, flagged, beta=2, zero_division=0),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "flagged": int(flagged.sum()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def choose_risk_threshold(validation, probabilities):
    scores = [
        threshold_metrics(validation, probabilities, step / 100)
        for step in range(5, 96)
    ]
    selected = max(scores, key=lambda row: (row["f2"], row["precision"], row["threshold"]))
    return {
        "threshold": selected["threshold"],
        "criterion": "F2 Dropout",
        "validation": selected,
        "validation_brier": brier_score_loss(validation.eq(DROPOUT), probabilities),
        "validation_curve": scores,
    }


def search_candidates(training, cv, models):
    results = []
    fitted = {}
    for feature_set, columns in FEATURE_SETS.items():
        for name, estimator in models.items():
            if name == BASELINE and feature_set != "Inti":
                continue
            search = GridSearchCV(
                estimator, PARAM_GRIDS.get(name, {}), scoring=SCORING,
                refit="macro_f1", cv=cv, error_score="raise", n_jobs=1,
            )
            search.fit(training[columns], training[TARGET])
            scores, best = search.cv_results_, search.best_index_
            results.append({
                "model": name, "feature_set": feature_set, "feature_count": len(columns),
                **{f"{metric}_mean": float(scores[f"mean_test_{metric}"][best]) for metric in METRICS},
                "macro_f1_std": float(scores["std_test_macro_f1"][best]),
                "macro_f1_folds": [float(scores[f"split{n}_test_macro_f1"][best]) for n in range(FOLDS)],
                "params": search.best_params_,
                "trials": len(scores["params"]),
                "search_results": [
                    {"params": params, "mean": float(mean), "std": float(std)}
                    for params, mean, std in zip(
                        scores["params"], scores["mean_test_macro_f1"], scores["std_test_macro_f1"],
                    )
                ],
            })
            fitted[name, feature_set] = search.best_estimator_
    return sorted(results, key=lambda row: (-row["macro_f1_mean"], row["feature_count"], row["model"])), fitted


def train_model(data):
    training, validation, test = split_experiment(data)
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    with threadpool_limits(limits=1):
        results, fitted = search_candidates(training, cv, candidates())
        selected = {}
        for row in results:
            selected.setdefault(row["model"], row)
        winner = next(row for row in results if row["model"] != BASELINE)
        columns = FEATURE_SETS[winner["feature_set"]]

        probability_models = {}
        for name, row in selected.items():
            estimator = fitted[name, row["feature_set"]]
            probability_models[name] = estimator
            if name == "SVM":
                # Internal calibration uses only development training folds.
                fields = FEATURE_SETS[row["feature_set"]]
                probability_models[name] = CalibratedClassifierCV(clone(estimator), cv=cv).fit(
                    training[fields], training[TARGET]
                )

        best_name = winner["model"]
        fitted_winner = fitted[best_name, winner["feature_set"]]
        probability_winner = probability_models[best_name]
        validation_prob = aligned_probabilities(probability_winner, validation[columns])[DROPOUT]
        risk = choose_risk_threshold(validation[TARGET], validation_prob)

        background = training[columns].sample(n=min(16, len(training)), random_state=SEED)
        sample = validation[columns].sample(n=min(SHAP_SAMPLE_SIZE, len(validation)), random_state=SEED)
        explainer, preprocessing = build_explainer(fitted_winner, probability_winner, background)
        values, bases = explain(explainer, preprocessing, sample)
        shap_probs = probability_winner.predict_proba(sample)
        np.testing.assert_allclose(bases + values.sum(axis=1), shap_probs, atol=2e-6, rtol=1e-5)
        global_shap = {
            "sample_rows": len(sample),
            "per_class": {
                label: dict(zip(columns, np.abs(values[:, :, index]).mean(axis=0).tolist()))
                for index, label in enumerate(probability_winner.classes_)
            },
        }

        # The holdout is read only after model, feature set, and threshold are fixed.
        comparisons = {}
        for name, row in selected.items():
            fields = FEATURE_SETS[row["feature_set"]]
            estimator = fitted[name, row["feature_set"]]
            weights = getattr(estimator.named_steps["model"], "feature_importances_", None)
            comparisons[name] = {
                "feature_set": row["feature_set"],
                "features": fields,
                "scaling": estimator.named_steps["scaler"] != "passthrough",
                "cv": row,
                "test": evaluate(estimator, probability_models[name], test, fields),
                "feature_importance": dict(zip(fields, weights.tolist())) if weights is not None else {},
            }
        test_prob = aligned_probabilities(probability_winner, test[columns])[DROPOUT]
        risk["test"] = threshold_metrics(test[TARGET], test_prob, risk["threshold"])
        risk["test_brier"] = brier_score_loss(test[TARGET].eq(DROPOUT), test_prob)

    report = {
        "artifact_version": ARTIFACT_VERSION,
        "model": best_name,
        "feature_set": winner["feature_set"],
        "features": columns,
        "classes": CLASSES,
        "train_rows": len(training),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "seed": SEED,
        "cv_folds": FOLDS,
        "cv": results,
        "comparisons": comparisons,
        "test": comparisons[best_name]["test"],
        "baseline_test": comparisons[BASELINE]["test"],
        "risk": risk,
        "shap": global_shap,
        "sklearn_version": sklearn.__version__,
    }
    return {
        "estimator": fitted_winner,
        "probability_estimator": probability_winner if best_name == "SVM" else None,
        "shap_background": background,
        "report": report,
    }

def run_experiment(path=DATA_PATH):
    artifact = train_model(load_data(path))
    artifact["report"]["dataset_sha256"] = sha256(path.read_bytes()).hexdigest()
    return artifact


def main():
    artifact = run_experiment()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False) as file:
        temp_path = Path(file.name)
    try:
        joblib.dump(artifact, temp_path, compress=3)
        os.chmod(temp_path, 0o644)
        os.replace(temp_path, MODEL_PATH)
    finally:
        temp_path.unlink(missing_ok=True)
    report = artifact["report"]
    print(json.dumps({
        "model": report["model"], "features": report["features"],
        "cv": report["comparisons"][report["model"]]["cv"],
        "test": {key: report["test"][key] for key in METRICS},
        "risk_threshold": report["risk"]["threshold"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
