"""SHAP for the exact probability model used by StudentInsight."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def build_explainer(estimator, probability_estimator, background):
    # Loading SHAP is deferred until offline training or a local explanation.
    import shap

    model = estimator.named_steps["model"]
    if type(model).__name__ in {"RandomForestClassifier", "DecisionTreeClassifier"}:
        return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent"), estimator[:-1]

    columns = list(background.columns)

    def predict(values):
        frame = pd.DataFrame(values, columns=columns)
        return probability_estimator.predict_proba(frame)

    # Exact Shapley values are tractable for at most eight predictors.
    return shap.Explainer(predict, background.to_numpy(), algorithm="exact"), None


def explain(explainer, preprocessing, frame):
    values = preprocessing.transform(frame) if preprocessing is not None else frame.to_numpy()
    with threadpool_limits(limits=1):
        explanation = explainer(values)
    return np.asarray(explanation.values), np.asarray(explanation.base_values)
