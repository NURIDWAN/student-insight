"""Streamlit workflows for academic early warning."""
from hashlib import sha256

import pandas as pd
import plotly.express as px
import streamlit as st

from assessment import (
    MAX_BATCH_ROWS, PROBABILITY_COLUMNS, RISK_LEVELS, BatchInputError, assess,
    csv_bytes, probability_model, read_batch, validate_inputs,
)
from dataset_info import PLOT_LABELS
from explanations import build_explainer, explain
from train import CLASSES, DROPOUT, FEATURES, SEMESTER


def numeric_fields(fields, prefix, defaults):
    values = {}
    panels = st.columns(2)
    for i, field in enumerate(fields):
        label, minimum, maximum, default = FEATURES[field]
        decimal = isinstance(maximum, float)
        values[field] = panels[i % 2].number_input(
            label, min_value=minimum, max_value=maximum,
            value=defaults.get(field, default), step=0.1 if decimal else 1,
            key=f"{prefix}:{field}", help=f"Rentang {minimum:g}–{maximum:g}.",
        )
    return values


def download_predictions(frame, label, filename, *, index=False):
    st.download_button(label, csv_bytes(frame, index=index), filename, "text/csv", on_click="ignore")


def assessment_page(artifact, revision):
    report = artifact["report"]
    columns = report["features"]
    st.title("Asesmen Risiko")
    st.caption("Perkirakan status akhir studi dan identifikasi kebutuhan tindak lanjut dari catatan semester pertama.")
    st.info("Gunakan hasil untuk mengarahkan percakapan pendampingan. Keputusan akademik tetap memerlukan tinjauan manusia.")
    with st.form("student", border=True):
        st.subheader("Catatan akademik")
        values = numeric_fields(columns, "individual", {})
        st.caption("Isi rata-rata nilai semester pertama dengan 0 jika belum ada unit lulus.")
        submitted = st.form_submit_button("Hitung risiko", type="primary")
    if submitted:
        if error := validate_inputs(values):
            st.session_state.pop("individual_case", None)
            st.error(error)
            return
        st.session_state["individual_case"] = (revision, values)

    case = st.session_state.get("individual_case")
    if case is None or case[0] != revision:
        return
    student = pd.DataFrame([case[1]], columns=columns)
    result = assess(artifact, student)
    row = result.iloc[0]
    with st.container(border=True):
        st.subheader(row["indikator_risiko"])
        score, status = st.columns(2)
        score.metric("Probabilitas Dropout", f"{row['prob_dropout']:.1%}")
        status.metric("Prediksi status", row["prediksi"])
        st.write(row["rekomendasi"])
        st.caption(f"Prioritas ditandai mulai {row['ambang_dropout']:.0%}, berdasarkan F2 pada validasi terpisah.")
        st.dataframe(pd.DataFrame({
            "Status": CLASSES, "Probabilitas": row[PROBABILITY_COLUMNS].to_numpy(dtype=float),
        }), hide_index=True, column_config={"Probabilitas": st.column_config.NumberColumn(format="percent")})
        download_predictions(result, "Unduh asesmen CSV", "studentinsight-asesmen.csv")

    if st.toggle("Tampilkan penjelasan SHAP", value=False):
        with st.spinner("Menghitung kontribusi fitur…"):
            local_explanation(artifact, student, revision)


@st.cache_resource(show_spinner=False, max_entries=1)
def tree_shap_resource(revision, _artifact):
    return build_explainer(
        _artifact["estimator"], probability_model(_artifact), _artifact["shap_background"],
    )


def local_explanation(artifact, student, revision):
    model = probability_model(artifact)
    explainer, preprocessing = tree_shap_resource(revision, artifact)
    values, bases = explain(explainer, preprocessing, student)
    index = list(model.classes_).index(DROPOUT)
    baseline, impacts = bases[0, index], values[0, :, index]
    output = baseline + impacts.sum()
    frame = pd.DataFrame({
        "Fitur": [PLOT_LABELS[field] for field in student.columns],
        "Nilai": student.iloc[0].to_numpy(),
        "Kontribusi": impacts * 100,
    }).sort_values("Kontribusi", key=abs, ascending=True)
    chart = px.bar(
        frame, x="Kontribusi", y="Fitur", orientation="h", hover_data=["Nilai"],
        color=frame["Kontribusi"].ge(0).map({True: "Menaikkan", False: "Menurunkan"}),
        color_discrete_map={"Menaikkan": "#B45309", "Menurunkan": "#2563EB"},
        labels={"Kontribusi": "Kontribusi (poin persentase)", "color": "Arah"},
    )
    chart.update_layout(height=340, margin={"t": 10, "b": 10}, legend={"orientation": "h"})
    st.subheader("Kontribusi fitur terhadap Dropout")
    st.caption(f"Probabilitas dasar SHAP {baseline:.1%} + kontribusi bersih {impacts.sum() * 100:+.1f} pp = {output:.1%}.")
    st.plotly_chart(chart, width="stretch")
    st.caption("Kontribusi menjelaskan keluaran model untuk kasus ini. Hubungan sebab-akibat belum diuji.")


def global_explanation(artifact):
    report = artifact["report"]
    st.title("Penjelasan Model")
    st.caption(f"Kontribusi SHAP untuk {report['model']} pada {report['shap']['sample_rows']} contoh dari data validasi.")
    label = st.selectbox("Kelas yang dijelaskan", CLASSES)
    frame = pd.DataFrame([
        {"Fitur": PLOT_LABELS[field], "Rata-rata |SHAP|": weight * 100}
        for field, weight in report["shap"]["per_class"][label].items()
    ]).sort_values("Rata-rata |SHAP|")
    chart = px.bar(frame, x="Rata-rata |SHAP|", y="Fitur", orientation="h",
                   labels={"Rata-rata |SHAP|": "Rata-rata kontribusi absolut (pp)"})
    chart.update_traces(marker_color="#2563EB")
    chart.update_layout(height=360, margin={"t": 10, "b": 10})
    st.plotly_chart(chart, width="stretch")
    st.write("Semakin panjang batang, semakin besar perubahan probabilitas yang dikaitkan dengan fitur tersebut. "
             "Grafik global menunjukkan besaran rata-rata. Arah kontribusi per mahasiswa tersedia pada Asesmen Risiko.")
    st.caption("Fitur akademik yang saling berkorelasi dapat berbagi kontribusi. Gunakan hasil untuk meninjau pola model.")
    download_predictions(frame, "Unduh ringkasan SHAP CSV", f"studentinsight-shap-{label.lower()}.csv")


def batch_page(artifact, revision):
    st.title("Prediksi Batch")
    st.caption(f"Nilai hingga {MAX_BATCH_ROWS:,} baris akademik dari satu CSV dan unduh hasilnya.")
    columns = artifact["report"]["features"]
    template = pd.DataFrame([{field: FEATURES[field][3] for field in columns}])
    download_predictions(template, "Unduh template CSV", "studentinsight-template.csv")
    st.caption("Gunakan UTF-8, pemisah koma atau titik koma, dan titik untuk desimal. "
               "Gunakan template dengan data akademik saja. Untuk mencocokkan hasil, gunakan nomor baris CSV.")
    upload = st.file_uploader("Unggah CSV akademik (maksimal 2 MB)", type=["csv"], key="batch_csv")
    if upload is None:
        st.session_state.pop("batch_assessment", None)
        return
    payload = upload.getvalue()
    signature = (revision, sha256(payload).hexdigest())
    saved = st.session_state.get("batch_assessment")
    if saved is not None and saved[0] != signature:
        st.session_state.pop("batch_assessment")
        saved = None

    if st.button("Proses CSV", type="primary"):
        try:
            inputs, extra = read_batch(payload, columns)
        except BatchInputError as error:
            st.error(str(error))
            if error.issues:
                st.dataframe({"Detail validasi": error.issues}, hide_index=True, width="stretch")
            return
        with st.spinner("Menghitung prediksi batch…"):
            result = assess(artifact, inputs).sort_values("prob_dropout", ascending=False, kind="stable")
        saved = (signature, result, len(extra))
        st.session_state["batch_assessment"] = saved
    if saved is None:
        return

    _, result, ignored = saved
    if ignored:
        st.info(f"{ignored} kolom tambahan diabaikan dan dikeluarkan dari hasil.")
    panels = st.columns(2)
    panels[0].metric("Baris berhasil dinilai", len(result), border=True)
    panels[1].metric("Prioritas pendampingan", int(result["indikator_risiko"].eq(RISK_LEVELS[0]).sum()), border=True)
    selected = st.selectbox("Filter risiko", ["Semua", *RISK_LEVELS])
    visible = result if selected == "Semua" else result[result["indikator_risiko"].eq(selected)]
    if visible.empty:
        st.info("Tidak ada baris untuk indikator risiko yang dipilih.")
    display = visible.reset_index()[["baris_csv", "prediksi", "indikator_risiko", *PROBABILITY_COLUMNS]]
    st.dataframe(
        display, hide_index=True, width="stretch",
        column_config={name: st.column_config.NumberColumn(format="percent") for name in PROBABILITY_COLUMNS},
    )
    if not visible.empty:
        download_predictions(visible, "Unduh hasil sesuai filter", "studentinsight-batch.csv", index=True)


def what_if_page(artifact):
    report = artifact["report"]
    fields = report["features"]
    st.title("Analisis What-if")
    st.caption("Bandingkan prediksi terhadap dua skenario catatan akademik dengan model dan ambang yang sama.")
    st.info("Perubahan probabilitas menggambarkan respons model. Dampak nyata dari suatu intervensi belum diuji.")
    changed_defaults = {f"{SEMESTER} (approved)": 6, f"{SEMESTER} (grade)": 13.0}
    with st.form("scenarios"):
        st.subheader("Sebelum")
        old = numeric_fields(fields, "before", {})
        st.subheader("Sesudah")
        new = numeric_fields(fields, "after", changed_defaults)
        if not st.form_submit_button("Bandingkan skenario", type="primary"):
            return
    for label, values in (("Sebelum", old), ("Sesudah", new)):
        if error := validate_inputs(values):
            st.error(f"{label} · {error}")
            return
    scenarios = pd.DataFrame([old, new], columns=fields, index=pd.Index(["Sebelum", "Sesudah"], name="skenario"))
    results = assess(artifact, scenarios)
    left, right = st.columns(2)
    left.metric("Probabilitas Dropout sebelum", f"{results.at['Sebelum', 'prob_dropout']:.1%}", border=True)
    difference = 100 * (results.at["Sesudah", "prob_dropout"] - results.at["Sebelum", "prob_dropout"])
    right.metric("Probabilitas Dropout sesudah", f"{results.at['Sesudah', 'prob_dropout']:.1%}",
                 delta=f"{difference:+.1f} pp", delta_color="off", border=True)
    st.dataframe(
        results[["prediksi", "indikator_risiko", *PROBABILITY_COLUMNS]].reset_index(),
        hide_index=True, width="stretch",
        column_config={name: st.column_config.NumberColumn(format="percent") for name in PROBABILITY_COLUMNS},
    )
    changes = pd.DataFrame({"Sebelum": old, "Sesudah": new}).rename(index=PLOT_LABELS)
    changes = changes[changes["Sebelum"].ne(changes["Sesudah"])]
    if not changes.empty:
        with st.expander("Atribut yang berubah"):
            st.dataframe(changes, width="stretch")
    download_predictions(results, "Unduh perbandingan CSV", "studentinsight-what-if.csv", index=True)
