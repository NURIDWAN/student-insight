import json
import unittest
from hashlib import sha256
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

from assessment import (
    MONITOR, PRIORITY, PROBABILITY_COLUMNS, BatchInputError, assess, csv_bytes,
    probability_model, read_batch,
)
from explanations import build_explainer, explain
from train import (
    ARTIFACT_VERSION, BASELINE, CLASSES, DATA_PATH, FEATURES, MODEL_PATH, ROOT,
    SEMESTER, TARGET, aligned_probabilities, choose_risk_threshold, load_data,
    split_experiment, threshold_metrics,
)


def page_for(name):
    return AppTest.from_string(f"from app import {name}\n{name}()", default_timeout=30).run()


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = joblib.load(MODEL_PATH)
        cls.report = cls.artifact["report"]
        cls.fields = cls.report["features"]
        cls.data = load_data()
        cls.training, cls.validation, cls.test = split_experiment(cls.data)

    def test_artifact_matches_dataset_and_disjoint_partitions(self):
        report = self.report
        estimator = self.artifact["estimator"]
        self.assertEqual(report["artifact_version"], ARTIFACT_VERSION)
        self.assertEqual(report["dataset_sha256"], sha256(DATA_PATH.read_bytes()).hexdigest())
        self.assertEqual(list(estimator.feature_names_in_), self.fields)
        self.assertTrue(set(self.fields) <= FEATURES.keys())
        parts = [self.training, self.validation, self.test]
        self.assertEqual(len(set.union(*(set(part.index) for part in parts))), sum(map(len, parts)))
        self.assertEqual([len(part) for part in parts],
                         [report[f"{key}_rows"] for key in ("train", "validation", "test")])
        prediction = estimator.predict(self.test[self.fields])
        self.assertAlmostEqual(np.mean(prediction == self.test[TARGET]), report["test"]["accuracy"])
        self.assertEqual(np.sum(report["test"]["confusion_matrix"]), len(self.test))

    def test_selection_and_risk_threshold_use_distinct_validation_stages(self):
        report = self.report
        eligible = [row for row in report["cv"] if row["model"] != BASELINE]
        winner = max(eligible, key=lambda row: (row["macro_f1_mean"], -row["feature_count"]))
        self.assertEqual(winner["model"], report["model"])
        self.assertEqual(winner["feature_set"], report["feature_set"])
        for name in ("SVM", "Decision Tree", "Random Forest", "Gaussian Naive Bayes"):
            self.assertGreater(report["comparisons"][name]["cv"]["trials"], 1)
        model = probability_model(self.artifact)
        probabilities = aligned_probabilities(model, self.validation[self.fields])
        risk = choose_risk_threshold(self.validation[TARGET], probabilities["Dropout"])
        self.assertEqual(risk["validation"], report["risk"]["validation"])
        test_prob = aligned_probabilities(model, self.test[self.fields])
        self.assertEqual(threshold_metrics(self.test[TARGET], test_prob["Dropout"], risk["threshold"]),
                         report["risk"]["test"])
        for label in CLASSES:
            auc = roc_auc_score(self.test[TARGET].eq(label), test_prob[label])
            self.assertAlmostEqual(auc, report["test"]["roc"]["per_class"][label]["auc"])
        json.dumps(report, allow_nan=False)

    def test_shap_values_reconstruct_model_probabilities(self):
        artifact = self.artifact
        model = probability_model(artifact)
        samples = self.validation[self.fields].iloc[:3]
        explainer, transform = build_explainer(artifact["estimator"], model, artifact["shap_background"])
        values, bases = explain(explainer, transform, samples)
        np.testing.assert_allclose(bases + values.sum(axis=1), model.predict_proba(samples), atol=2e-6)
        self.assertEqual(set(self.report["shap"]["per_class"]), set(CLASSES))

    def test_full_uci_csv_is_accepted_for_batch_and_extra_columns_are_excluded(self):
        frame, extras = read_batch(DATA_PATH.read_bytes(), self.fields)
        self.assertEqual(len(frame), len(self.data))
        self.assertIn(TARGET, extras)
        results = assess(self.artifact, frame).sort_values("prob_dropout", ascending=False)
        np.testing.assert_allclose(results[PROBABILITY_COLUMNS].sum(axis=1), 1.0)
        expected = np.where(results["prob_dropout"] >= self.report["risk"]["threshold"], PRIORITY, MONITOR)
        np.testing.assert_array_equal(results["indikator_risiko"], expected)
        roundtrip = pd.read_csv(BytesIO(csv_bytes(results.head(3), index=True)))
        self.assertIn("baris_csv", roundtrip)
        self.assertNotIn(TARGET, roundtrip)
        self.assertNotIn("Nacionality", roundtrip)

    def test_malformed_csv_is_rejected_before_inference(self):
        valid = pd.DataFrame([{field: FEATURES[field][3] for field in self.fields}])
        with self.assertRaisesRegex(BatchInputError, "belum lengkap"):
            read_batch(b"course\n123\n", self.fields)
        duplicate = (",".join([*self.fields, self.fields[0]]) + "\n").encode()
        with self.assertRaisesRegex(BatchInputError, "unik"):
            read_batch(duplicate, self.fields)
        self.assertEqual(len(read_batch(valid.to_csv(index=False, quoting=1).encode(), self.fields)[0]), 1)
        for incorrect in ("NaN", "inf", "-1", "7.1", "27", ""):
            invalid = valid.assign(**{f"{SEMESTER} (approved)": incorrect})
            with self.subTest(value=incorrect), self.assertRaisesRegex(BatchInputError, "1 baris gagal"):
                read_batch(csv_bytes(invalid), self.fields)


class StreamlitChecks(unittest.TestCase):
    def test_dashboard_entry_point(self):
        app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Dashboard")
        self.assertEqual(app.metric[0].value, "4.424")

    def test_pages_render(self):
        for name in ("dataset_page", "eda", "preprocessing", "evaluation", "explanation_page", "about"):
            with self.subTest(page=name):
                page = page_for(name)
                self.assertFalse(page.exception)
                self.assertFalse(page.error)
                self.assertEqual(len(page.title), 1)

    def test_eda_filters_and_roc_model_selection(self):
        eda = page_for("eda")
        eda.multiselect[0].set_value([]).run()
        self.assertIn("Tidak ada mahasiswa", eda.info[0].value)
        eda.multiselect[0].set_value(["Dropout"]).run()
        self.assertGreater(len(eda.get("plotly_chart")), 0)
        self.assertFalse(eda.exception)
        evaluation = page_for("evaluation")
        evaluation.selectbox[0].set_value("SVM").run()
        self.assertFalse(evaluation.exception)
        self.assertTrue(any("Macro AUC OvR" in text.value for text in evaluation.caption))
        self.assertEqual(len(evaluation.get("download_button")), 2)

    def test_assessment_and_local_shap_and_inconsistent_input(self):
        page = page_for("prediction")
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual({metric.label for metric in page.metric}, {"Probabilitas Dropout", "Prediksi status"})
        self.assertEqual(len(page.get("download_button")), 1)
        page.toggle[0].set_value(True).run()
        self.assertFalse(page.exception)
        self.assertTrue(any("Kontribusi fitur terhadap Dropout" in header.value for header in page.subheader))
        page.number_input(key=f"individual:{SEMESTER} (approved)").set_value(20)
        page.button[0].click().run()
        self.assertIn("tidak boleh melebihi unit terdaftar", page.error[0].value)
        self.assertFalse(page.metric)

    def test_batch_upload_filter_export_and_replacement(self):
        artifact = joblib.load(MODEL_PATH)
        fields = artifact["report"]["features"]
        frame = load_data().loc[:, fields].head(12)
        page = page_for("batch_prediction")
        page.file_uploader[0].upload("cohort.csv", csv_bytes(frame), "text/csv").run()
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[0].value, "12")
        self.assertEqual(len(page.get("download_button")), 2)
        page.selectbox[0].set_value(PRIORITY).run()
        self.assertTrue(page.dataframe[0].value["indikator_risiko"].eq(PRIORITY).all())
        page.file_uploader[0].upload("broken.csv", b"invalid\n0\n", "text/csv").run()
        self.assertFalse(page.metric)
        page.button[0].click().run()
        self.assertIn("belum lengkap", page.error[0].value)
        self.assertEqual(len(page.get("download_button")), 1)

    def test_what_if_shares_model_and_can_export(self):
        page = page_for("what_if")
        page.button[0].click().run()
        self.assertFalse(page.exception)
        result = page.dataframe[0].value
        self.assertEqual(list(result["skenario"]), ["Sebelum", "Sesudah"])
        self.assertNotEqual(result["prob_dropout"].iloc[0], result["prob_dropout"].iloc[1])
        self.assertEqual(len(page.get("download_button")), 1)


if __name__ == "__main__":
    unittest.main()
