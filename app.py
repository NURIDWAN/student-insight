import json
from hashlib import sha256
import pickle

import altair as alt
import joblib
import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st

from assessment import csv_bytes
from dataset_info import PLOT_LABELS, PROFILE_FIELDS, feature_catalog
from train import (
    ARTIFACT_VERSION, BASELINE, CLASSES, DATA_PATH, DATA_URL, FEATURES, FEATURE_SETS,
    METRICS, MODEL_PATH, SEMESTER, TARGET, load_data, split_experiment,
)

from warning_ui import assessment_page, batch_page, global_explanation, what_if_page

CLASS_COLORS = ["#B45309", "#64748B", "#2563EB"]
COLOR_MAP = dict(zip(CLASSES, CLASS_COLORS))


@st.cache_data(show_spinner=False, max_entries=1)
def dataset(modified_at):
    return load_data()


@st.cache_resource(show_spinner=False, max_entries=1)
def model_artifact(model_modified_at, data_modified_at):
    artifact = joblib.load(MODEL_PATH)
    report = artifact["report"]
    if (
        report.get("artifact_version") != ARTIFACT_VERSION
        or report.get("dataset_sha256") != sha256(DATA_PATH.read_bytes()).hexdigest()
        or report.get("sklearn_version") != sklearn.__version__
    ):
        raise ValueError("Artefak model berbeda dari versi kode, CSV, atau scikit-learn.")
    return artifact


def get_artifact():
    try:
        return model_artifact(MODEL_PATH.stat().st_mtime_ns, DATA_PATH.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError):
        st.error("Artefak model tidak tersedia atau tidak cocok. Jalankan `python train.py` dari folder proyek.")
        st.stop()


def get_data():
    try:
        return dataset(DATA_PATH.stat().st_mtime_ns)
    except (OSError, ValueError):
        st.error("CSV proyek tidak dapat dibaca. Periksa `data/data.csv`.")
        st.stop()


def heading(title, description):
    st.title(title)
    st.caption(description)


def metrics(items):
    for panel, (label, value) in zip(st.columns(len(items)), items):
        panel.metric(label, value, border=True)


def format_count(value):
    return f"{value:,}".replace(",", ".")


def target_color(legend=None):
    return alt.Color(
        f"{TARGET}:N", title="Status", scale=alt.Scale(domain=CLASSES, range=CLASS_COLORS),
        legend=legend,
    )


def target_counts(data):
    counts = data[TARGET].value_counts().reindex(CLASSES).rename("Mahasiswa").reset_index()
    counts["Proporsi"] = counts["Mahasiswa"] / len(data)
    return counts


def class_chart(data, *, donut=False):
    chart = alt.Chart(target_counts(data))
    tips = [alt.Tooltip(f"{TARGET}:N", title="Status"), "Mahasiswa:Q", alt.Tooltip("Proporsi:Q", format=".1%")]
    if donut:
        return chart.mark_arc(innerRadius=48, outerRadius=80).encode(
            theta="Mahasiswa:Q", color=target_color(alt.Legend(orient="bottom")),
            order=alt.Order(f"{TARGET}:N"), tooltip=tips,
        ).properties(height=245)
    return chart.mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(f"{TARGET}:N", title=None, sort=CLASSES), y="Mahasiswa:Q",
        color=target_color(), tooltip=tips,
    ).properties(height=235)


def comparison_rows(report):
    fields = ("model", "feature_set", "macro_f1_mean")
    return pd.DataFrame([
        {field: item["cv"][field] for field in fields}
        for name, item in report["comparisons"].items() if name != BASELINE
    ]).sort_values("macro_f1_mean", ascending=False)


def dashboard():
    data, report = get_data(), get_artifact()["report"]
    heading("Dashboard", "Academic Early Warning System untuk catatan hingga akhir semester pertama.")
    counts = data[TARGET].value_counts()
    with st.container(key="dashboard_metrics"):
        metrics([("Total mahasiswa", format_count(len(data)))] + [
            (name, format_count(counts[name])) for name in ("Graduate", "Dropout", "Enrolled")
        ])
    with st.container(border=True):
        st.subheader("Ambang pendampingan Dropout")
        risk = report["risk"]
        st.write(f"Probabilitas mulai **{risk['threshold']:.0%}** menandai prioritas pendampingan. "
                 f"Pada data uji, sistem menandai **{risk['test']['tp']} dari "
                 f"{risk['test']['tp'] + risk['test']['fn']}** kasus Dropout.")
        st.caption(f"Precision {risk['test']['precision']:.1%} · Recall {risk['test']['recall']:.1%} "
                   "· Lihat Evaluasi Model untuk trade-off ambang.")
    distribution, comparison = st.columns([1, 2], gap="medium")
    with distribution.container(border=True):
        st.subheader("Distribusi status")
        st.altair_chart(class_chart(data, donut=True), width="stretch")
    with comparison.container(border=True):
        st.subheader("Perbandingan algoritma")
        rows = comparison_rows(report)
        rows["display_name"] = rows["model"].replace({
            "Histogram gradient boosting berbobot": "Hist. gradient boosting",
        })
        chart = alt.Chart(rows).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("macro_f1_mean:Q", title="Rata-rata F1-macro CV", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("display_name:N", title=None, sort="-x", axis=alt.Axis(labelLimit=145)),
            color=alt.condition(alt.datum.model == report["model"], alt.value("#2563EB"), alt.value("#94A3B8")),
            tooltip=["model:N", "feature_set:N", alt.Tooltip("macro_f1_mean:Q", title="F1-macro CV", format=".3f")],
        ).properties(height=245)
        st.altair_chart(chart, width="stretch")
    with st.container(border=True):
        st.subheader(f"Model terpilih · {report['model']}")
        selected = report["comparisons"][report["model"]]
        st.write(f"Set {selected['feature_set'].lower()} · {len(report['features'])} fitur · dipilih dari validasi silang data latih.")
        metrics([
            ("F1-macro CV", f"{selected['cv']['macro_f1_mean']:.3f}"),
            ("F1-macro uji", f"{report['test']['macro_f1']:.3f}"),
            ("Akurasi uji", f"{report['test']['accuracy']:.2%}"),
        ])


def dataset_page():
    data = get_data()
    heading("Dataset", "Predict Students’ Dropout and Academic Success · UCI Machine Learning Repository")
    metrics([("Baris", format_count(len(data))), ("Kolom", data.shape[1]), ("Fitur asal", data.shape[1] - 1)])
    st.write("Data historis dari satu institusi pendidikan tinggi di Portugal. Target mencatat status pada akhir durasi normal studi. Lisensi CC BY 4.0.")
    st.link_button("Buka sumber UCI", DATA_URL)
    preview, schema, summary = st.tabs(["Preview", "Tipe dan deskripsi fitur", "Statistik deskriptif"])
    with preview:
        limit = st.selectbox("Jumlah baris", [10, 25, 50, 100])
        st.dataframe(data.head(limit), hide_index=True, width="stretch")
    with schema:
        st.caption("Kode kategori disimpan sebagai angka di CSV. Lihat kamus kode lengkap pada sumber UCI.")
        st.dataframe(feature_catalog(data), hide_index=True, width="stretch")
    with summary:
        numeric = st.radio(
            "Cakupan", ["Fitur kandidat model", "Semua kolom numerik"], horizontal=True
        )
        selected = data[list(FEATURES)] if numeric == "Fitur kandidat model" else data.select_dtypes("number")
        st.dataframe(selected.describe().T.round(3), width="stretch")
        st.dataframe(target_counts(data), hide_index=True, width="stretch",
                     column_config={"Proporsi": st.column_config.NumberColumn(format="percent")})


def show_plot(figure, height=340):
    figure.update_layout(height=height, margin={"t": 15, "b": 15}, legend={"orientation": "h"})
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})


def eda():
    training, validation, test = split_experiment(get_data())
    heading("Exploratory Data Analysis", "Saring kelompok mahasiswa dan jelajahi indikator akademik dalam grafik Plotly.")
    panels = st.columns(2)
    scope = panels[0].selectbox("Partisi dataset", ["Latih", "Validasi", "Uji", "Semua"])
    sources = {"Latih": training, "Validasi": validation, "Uji": test}
    data = pd.concat(list(sources.values())).sort_index() if scope == "Semua" else sources[scope]
    selected = panels[1].multiselect("Status mahasiswa", CLASSES, default=CLASSES)
    units = panels[0].slider("Unit terdaftar semester 1", 0, 26, (0, 26))
    admission = panels[1].slider("Rentang nilai masuk", 0, 200, (0, 200))
    data = data.loc[
        data[TARGET].isin(selected)
        & data[f"{SEMESTER} (enrolled)"].between(*units)
        & data["Admission grade"].between(*admission)
    ]
    if data.empty:
        st.info("Tidak ada mahasiswa yang cocok. Perluas rentang atau pilih status lain.")
        return
    st.metric("Mahasiswa dalam filter", format_count(len(data)), border=True)
    plots = data[[*FEATURES, TARGET]].rename(columns=PLOT_LABELS)
    labels = list(PLOT_LABELS.values())
    color = {"color": TARGET, "color_discrete_map": COLOR_MAP, "category_orders": {TARGET: CLASSES}}

    overview, hist, box, scatter, correlation = st.tabs(["Profil kelas", "Histogram", "Boxplot", "Scatter", "Korelasi"])
    with overview:
        left, right = st.columns([1, 2], gap="medium")
        with left:
            counts = target_counts(data)
            show_plot(px.bar(counts, x=TARGET, y="Mahasiswa", **color), height=260)
        with right:
            st.subheader("Median akademik per status")
            profile = data.groupby(TARGET)[PROFILE_FIELDS].median().rename(columns=PLOT_LABELS)
            st.dataframe(profile.round(2), width="stretch")
            passed = profile[PLOT_LABELS[f"{SEMESTER} (approved)"]]
            st.caption("Median unit lulus · " + " · ".join(f"{name} {value:g}" for name, value in passed.items()))
    with hist:
        field = st.selectbox("Fitur histogram", labels, index=2)
        show_plot(px.histogram(plots, x=field, nbins=25, barmode="overlay", opacity=0.65, **color))
        st.caption(f"Median {field.lower()} pada subset ini adalah {plots[field].median():.2f}.")
    with box:
        field = st.selectbox("Fitur boxplot", labels, index=3)
        show_plot(px.box(plots, x=TARGET, y=field, points="outliers", **color))
        quartiles = plots.groupby(TARGET)[field].quantile([0.25, 0.75]).unstack()
        iqr = quartiles[0.75] - quartiles[0.25]
        lower = plots[TARGET].map(quartiles[0.25] - 1.5 * iqr)
        upper = plots[TARGET].map(quartiles[0.75] + 1.5 * iqr)
        outliers = int(((plots[field] < lower) | (plots[field] > upper)).sum())
        st.caption(f"{outliers} observasi berada di luar batas 1,5 IQR pada kelasnya.")
    with scatter:
        left, right = st.columns(2)
        x = left.selectbox("Sumbu X", labels)
        y = right.selectbox("Sumbu Y", labels, index=3)
        show_plot(px.scatter(plots, x=x, y=y, opacity=0.46, render_mode="svg", **color))
        st.caption("Gunakan zoom dan hover untuk memeriksa nilai yang bertumpuk.")
    with correlation:
        corr = plots[labels].corr(method="spearman")
        short = ["Masuk", "Terdaftar", "Lulus", "Nilai S1", "Nilai awal", "Rekognisi", "Evaluasi", "Tanpa evaluasi"]
        corr = corr.set_axis(short).set_axis(short, axis=1)
        show_plot(px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu",
                            aspect="auto", labels={"color": "Spearman"}))
        measured = corr.loc["Lulus", "Nilai S1"]
        if pd.notna(measured):
            st.caption(f"Korelasi Spearman unit lulus dan nilai semester pertama pada subset ini adalah {measured:.2f}.")
        else:
            st.caption("Korelasi tidak terdefinisi jika salah satu fitur konstan atau observasi terlalu sedikit.")


def preprocessing():
    data, artifact = get_data(), get_artifact()
    report = artifact["report"]
    training, validation, test = split_experiment(data)
    winner = report["comparisons"][report["model"]]
    heading("Preprocessing", "Pemeriksaan kualitas data dan transformasi sebelum pemodelan.")
    metrics([
        ("Sel kosong", format_count(data.isna().sum().sum())),
        ("Duplikat baris penuh", format_count(data.duplicated().sum())),
        ("Fitur model terpilih", len(report["features"])),
    ])
    with st.expander("Sel kosong per kolom"):
        st.dataframe(data.isna().sum().rename("Sel kosong").to_frame(), width="stretch")
    st.subheader("Sebelum dan sesudah preprocessing")
    fields = report["features"]
    transform = artifact["estimator"][:-1]
    parts = {"latih": training, "validasi": validation, "uji": test}
    transformed = {name: pd.DataFrame(transform.transform(frame[fields])) for name, frame in parts.items()}
    missing_selected = sum(frame[fields].isna().sum().sum() for frame in parts.values())
    st.dataframe([
        {"Tahap": "CSV asli", "Baris": len(data), "Fitur": data.shape[1] - 1, "Sel kosong": int(data.drop(columns=TARGET).isna().sum().sum())},
        {"Tahap": "Fitur terpilih sebelum imputasi", "Baris": sum(len(frame) for frame in parts.values()), "Fitur": len(report["features"]), "Sel kosong": int(missing_selected)},
        *({"Tahap": f"Matriks {name} setelah pipeline", "Baris": len(frame), "Fitur": frame.shape[1],
           "Sel kosong": int(frame.isna().sum().sum())} for name, frame in transformed.items()),
    ], hide_index=True, width="stretch")
    st.subheader("Seleksi fitur dan transformasi")
    st.write("Set inti memakai empat indikator akademik. Set lengkap menambahkan empat indikator akademik lain. "
             "Seluruh data semester kedua dan target dikeluarkan dari fitur. Pemilihan set dilakukan lewat CV data latih.")
    st.dataframe([
        {"Fitur": PLOT_LABELS[field], "Set": "Inti dan lengkap" if field in FEATURE_SETS["Inti"] else "Lengkap",
         "Model terpilih": "Ya" if field in report["features"] else "—"}
        for field in FEATURES
    ], hide_index=True, width="stretch")
    st.write("Fitur model berupa nilai dan jumlah, sehingga tidak memerlukan encoding. Imputasi median dipelajari "
             "dalam setiap fold latih. SVM dan regresi logistik memakai StandardScaler dalam pipeline.")
    st.caption(f"StandardScaler untuk model terpilih · {'aktif' if winner['scaling'] else 'tidak diperlukan'}")
    st.subheader("Pembagian data terstratifikasi")
    st.write(f"Data dibagi menjadi latih, validasi ambang, dan uji dengan seed {report['seed']}. "
             f"GridSearchCV memakai {report['cv_folds']} fold pada bagian latih.")
    st.dataframe(pd.DataFrame({
        "Latih": training[TARGET].value_counts(), "Validasi": validation[TARGET].value_counts(),
        "Uji": test[TARGET].value_counts(),
    }).reindex(CLASSES), width="stretch")


def evaluation():
    report = get_artifact()["report"]
    comparisons = report["comparisons"]
    winner = comparisons[report["model"]]
    heading("Evaluasi Model", "Perbandingan validasi silang dan pengukuran akhir pada data uji.")
    st.info(
        f"{report['model']} dengan set {winner['feature_set'].lower()} dipilih karena F1-macro CV tertinggi "
        f"({winner['cv']['macro_f1_mean']:.3f}). F1-macro memberi bobot yang sama pada ketiga kelas. "
        "Skor data uji dihitung setelah pemilihan model dan set fitur."
    )
    cv_tab, test_tab, risk_tab = st.tabs(["Tuning dan CV", "Data uji", "Ambang Dropout"])
    with cv_tab:
        rows = pd.DataFrame(report["cv"])
        cols = {"model": "Algoritma", "feature_set": "Set fitur",
                **{f"{name}_mean": label for name, label in METRICS.items()},
                "macro_f1_std": "SD F1-macro", "trials": "Kombinasi"}
        st.dataframe(rows[list(cols)].rename(columns=cols).round(4), hide_index=True, width="stretch")
        st.caption("GridSearchCV memilih konfigurasi berdasarkan rata-rata F1-macro lima fold latih. "
                   "Dummy menjadi pembanding kelas mayoritas.")
    with test_tab:
        table = pd.DataFrame([
            {"Algoritma": name, "Set fitur": item["feature_set"],
             **{label: item["test"][key] for key, label in METRICS.items()},
             "Macro AUC OvR": item["test"]["roc"]["macro_auc"]}
            for name, item in comparisons.items()
        ])
        st.dataframe(table.round(4), hide_index=True, width="stretch")
        st.download_button("Unduh perbandingan CSV", csv_bytes(table), "studentinsight-evaluasi.csv",
                           "text/csv", on_click="ignore")
    with risk_tab:
        threshold_review(report["risk"])
    st.subheader("Hasil per algoritma")
    name = st.selectbox("Algoritma untuk diperiksa", list(comparisons))
    item = comparisons[name]
    test = item["test"]
    st.caption("F1-macro per fold latih · " + " / ".join(f"{score:.3f}" for score in item["cv"]["macro_f1_folds"]))
    cv_scores = item["cv"]
    with st.expander("Konfigurasi dan skor GridSearchCV"):
        if cv_scores["params"]:
            st.json(cv_scores["params"], expanded=True)
        else:
            st.caption("Algoritma pembanding memakai konfigurasi tetap.")
        st.dataframe([
            {"Parameter": json.dumps(row["params"], ensure_ascii=False),
             "F1-macro CV": round(row["mean"], 4), "SD": round(row["std"], 4)}
            for row in cv_scores["search_results"]
        ], hide_index=True, width="stretch")
    st.subheader("ROC One-vs-Rest")
    roc = test["roc"]
    roc_rows = [
        {"FPR": fpr, "TPR": tpr, "Kelas": label, "AUC": curve["auc"]}
        for label, curve in roc["per_class"].items()
        for fpr, tpr in zip(curve["fpr"], curve["tpr"])
    ]
    chart = px.line(pd.DataFrame(roc_rows), x="FPR", y="TPR", color="Kelas",
                    color_discrete_map=COLOR_MAP, hover_data={"AUC": ":.3f"})
    chart.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"color": "#94A3B8", "dash": "dash"})
    show_plot(chart)
    st.caption(f"Macro AUC OvR {roc['macro_auc']:.3f} · " + " · ".join(
        f"{label} {curve['auc']:.3f}" for label, curve in roc["per_class"].items()
    ))
    matrix_panel, report_panel = st.columns(2, gap="medium")
    with matrix_panel.container(border=True):
        st.subheader("Confusion matrix")
        st.caption("Baris adalah status aktual. Kolom adalah prediksi.")
        matrix = pd.DataFrame(test["confusion_matrix"], index=CLASSES, columns=CLASSES)
        st.dataframe(matrix.rename_axis("Aktual ↓"), width="stretch")
    with report_panel.container(border=True):
        st.subheader("Classification report")
        report_rows = pd.DataFrame.from_dict(
            {key: test["per_class"][key] for key in [*CLASSES, "macro avg", "weighted avg"]}, orient="index"
        )
        report_rows["support"] = report_rows["support"].astype(int)
        st.dataframe(report_rows.round(3), width="stretch")
    if item["feature_importance"]:
        st.subheader("Feature importance")
        importance = pd.DataFrame([
            {"Fitur": PLOT_LABELS[field], "Importance": value} for field, value in item["feature_importance"].items()
        ])
        chart = alt.Chart(importance).mark_bar(color="#2563EB", cornerRadiusEnd=4).encode(
            x="Importance:Q", y=alt.Y("Fitur:N", sort="-x", title=None, axis=alt.Axis(labelLimit=155)),
            tooltip=["Fitur:N", alt.Tooltip("Importance:Q", format=".3f")],
        ).properties(height=235)
        st.altair_chart(chart, width="stretch")
        st.caption("Penurunan impuritas pada pohon. Nilai ini menggambarkan kontribusi pada model yang dilatih.")
    else:
        st.caption("Feature importance berbasis impuritas tersedia untuk Decision Tree dan Random Forest.")
    st.download_button("Unduh laporan lengkap JSON", json.dumps(report, ensure_ascii=False, indent=2),
                       "studentinsight-laporan.json", "application/json", on_click="ignore")


def threshold_review(risk):
    st.write("Ambang dipilih berdasarkan F2 Dropout pada data validasi. F2 menekankan recall agar lebih banyak "
             "mahasiswa yang mungkin memerlukan dukungan dapat ditinjau.")
    st.metric("Ambang terpilih", f"{risk['threshold']:.0%}", border=True)
    frame = pd.DataFrame(risk["validation_curve"]).melt(
        id_vars="threshold", value_vars=["precision", "recall", "f2", "specificity"],
        var_name="Metrik", value_name="Skor",
    )
    chart = px.line(frame, x="threshold", y="Skor", color="Metrik",
                    labels={"threshold": "Ambang probabilitas"})
    chart.update_xaxes(tickformat=".0%")
    chart.add_vline(x=risk["threshold"], line_dash="dash", line_color="#334155")
    show_plot(chart)
    st.dataframe([
        {"Partisi": label, "Precision": risk[key]["precision"], "Recall": risk[key]["recall"],
         "F2": risk[key]["f2"], "Specificity": risk[key]["specificity"],
         "Prioritas": risk[key]["flagged"], "TP": risk[key]["tp"], "FP": risk[key]["fp"],
         "FN": risk[key]["fn"], "TN": risk[key]["tn"], "Brier Dropout": risk[f"{key}_brier"]}
        for key, label in (("validation", "Validasi"), ("test", "Uji"))
    ], hide_index=True, width="stretch")
    st.caption("FP adalah mahasiswa yang ditandai dan tidak berstatus Dropout pada dataset. "
               "Ambang mengatur prioritas peninjauan, sementara status tiga kelas berasal dari prediksi model.")


def assessment_revision():
    return MODEL_PATH.stat().st_mtime_ns


def prediction():
    assessment_page(get_artifact(), assessment_revision())


def batch_prediction():
    batch_page(get_artifact(), assessment_revision())


def explanation_page():
    global_explanation(get_artifact())


def what_if():
    what_if_page(get_artifact())


def about():
    heading("Tentang StudentInsight", "Academic Early Warning System · UAS Machine Learning")
    st.subheader("Tujuan penelitian")
    st.write("Menguji seberapa baik data yang tersedia pada akhir semester pertama memperkirakan status Dropout, "
             "Enrolled, atau Graduate, dan membantu mengarahkan diskusi pendampingan akademik.")
    st.subheader("Metodologi")
    st.write("Audit dan eksplorasi data UCI, seleksi fitur sesuai batas waktu, pipeline preprocessing, "
             "tuning pada data latih, pemilihan ambang pada validasi terpisah, evaluasi holdout, dan penjelasan SHAP.")
    st.subheader("Batas penerapan")
    st.write("Model mempelajari data historis dari satu institusi. Performa lintas kampus dan angkatan belum diukur. "
             "Rekomendasi pendampingan perlu mempertimbangkan catatan dan kebutuhan mahasiswa. "
             "Prediktor hanya mencakup catatan akademik. Model belum diaudit untuk kesetaraan hasil antarkelompok.")
    st.write("Partisi uji sama dengan versi proyek sebelumnya. Hasil uji digunakan untuk perbandingan internal. "
             "Validasi prospektif dan pengujian pada institusi lain masih diperlukan.")
    st.subheader("Sumber dataset")
    st.write("Realinho, Vieira Martins, Machado, dan Baptista (2021). Predict Students’ Dropout and Academic Success. UCI Machine Learning Repository. CC BY 4.0.")
    st.link_button("Lihat dataset UCI", DATA_URL)
    st.subheader("Identitas kelompok")
    st.markdown("**Kelompok dan kelas** · [isi nama kelompok dan kelas]  \n"
                "**Anggota dan NIM** · [isi nama dan NIM setiap anggota]  \n"
                "**Dosen pengampu** · [isi nama dosen]")


def main():
    st.set_page_config(page_title="StudentInsight", page_icon=":material/school:", layout="wide")
    st.html("""
        <style>
        @media (max-width: 640px) {
            .st-key-dashboard_metrics [data-testid="stHorizontalBlock"] {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .st-key-dashboard_metrics [data-testid="stColumn"] {
                width: 100%;
                min-width: 0;
            }
        }
        </style>
    """)
    with st.sidebar:
        st.markdown("### StudentInsight")
        st.caption("Academic Early Warning System")
    page = st.navigation({
        "Ringkasan": [
            st.Page(dashboard, title="Dashboard", icon=":material/dashboard:", default=True),
        ],
        "Pendampingan": [
            st.Page(prediction, title="Asesmen Risiko", icon=":material/health_metrics:", url_path="prediksi"),
            st.Page(batch_prediction, title="Prediksi Batch", icon=":material/upload_file:", url_path="batch"),
            st.Page(what_if, title="Analisis What-if", icon=":material/compare_arrows:", url_path="what-if"),
            st.Page(explanation_page, title="Penjelasan Model", icon=":material/insights:", url_path="penjelasan"),
        ],
        "Data dan validasi": [
            st.Page(dataset_page, title="Dataset", icon=":material/database:", url_path="dataset"),
            st.Page(eda, title="Exploratory Data Analysis", icon=":material/monitoring:", url_path="eda"),
            st.Page(preprocessing, title="Preprocessing", icon=":material/tune:"),
            st.Page(evaluation, title="Evaluasi Model", icon=":material/assignment:", url_path="evaluasi"),
            st.Page(about, title="Tentang", icon=":material/info:", url_path="tentang"),
        ],
    }, expanded=True)
    page.run()


if __name__ == "__main__":
    main()
