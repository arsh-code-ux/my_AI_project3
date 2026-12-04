from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("SYMPTOMSENSE_API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="SymptomSense | Risk Screening", page_icon="+", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#172a2b; --muted:#607372; --paper:#f4f7f3; --teal:#086f68; --line:#dce7df; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:radial-gradient(ellipse at 92% 3%,#dceee1 0,transparent 28%),linear-gradient(180deg,#f6f8f4,#edf3ef); }
h1,h2,h3 { font-family:'Manrope',sans-serif!important; letter-spacing:0!important; }
.eyebrow {color:#397f76;text-transform:uppercase;font-size:12px;font-weight:700;letter-spacing:1px}
.notice {padding:15px 18px;border:1px solid #d5e5d7;background:#f4fbf2;border-radius:8px;color:#294c3d;font-size:14px}
.metric-label {font-size:13px;color:#607372}.small-note {font-size:12px;color:#687b79}
[data-testid="stSidebar"] {background:#e8f0e9;border-right:1px solid #d8e4da}
div[data-testid="stMetric"] {background:#fff;border:1px solid #dce7df;padding:14px;border-radius:8px}
button[kind="primary"] {background:#086f68;border-color:#086f68}
</style>
""", unsafe_allow_html=True)


def api_get(path: str, timeout: float = 3.0):
    response = requests.get(f"{API_URL}{path}", timeout=timeout)
    response.raise_for_status()
    return response.json()


def login_screen() -> None:
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.markdown('<div class="eyebrow">BCA 301 · AI fundamentals</div>', unsafe_allow_html=True)
        st.title("SymptomSense")
        st.subheader("A transparent screening-model demonstration")
        st.markdown("""This classroom project demonstrates tabular preprocessing, three supervised classifiers,
        evaluation, and an API-backed screening workflow. It is **not a medical product** and cannot diagnose illness.""")
        st.markdown('<div class="notice">The included dataset is synthetic and created for coursework. Do not enter real names, contact details, or other identifying health information.</div>', unsafe_allow_html=True)
    with right:
        st.markdown("### Demo access")
        username = st.text_input("Name or identifier", placeholder="For example: student-01", max_chars=60)
        role = st.selectbox("Access role", ["Student", "Reviewer"])
        if st.button("Enter workspace", type="primary", use_container_width=True):
            if not username.strip():
                st.error("Enter a non-empty identifier to continue.")
            else:
                st.session_state["user"] = username.strip()
                st.session_state["role"] = role
                st.rerun()
        st.caption("Demo session only. No password or production authentication is configured.")


def sidebar() -> str:
    st.sidebar.markdown("<div class='eyebrow'>SCREENINGS LAB</div>", unsafe_allow_html=True)
    st.sidebar.title("SymptomSense")
    st.sidebar.caption(f"Signed in as {st.session_state['user']} · {st.session_state['role']}")
    page = st.sidebar.radio("Workspace", ["Overview", "New screening", "History", "Model evaluation"], label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("Educational demo · Synthetic training data")
    if st.sidebar.button("Sign out", use_container_width=True):
        st.session_state.pop("user", None)
        st.rerun()
    return page


def get_history() -> list[dict]:
    try:
        return api_get("/history?limit=100")["items"]
    except requests.RequestException:
        st.warning("The API is not reachable. Start the backend service to load persisted records.")
        return []


def show_overview() -> None:
    st.markdown('<div class="eyebrow">WORKSPACE / OVERVIEW</div>', unsafe_allow_html=True)
    st.title("Screening overview")
    st.caption("A small, auditable view of demo predictions and model performance.")
    history = get_history()
    try:
        evaluation = api_get("/evaluation")
        selected = evaluation["selected_model"]
    except (requests.RequestException, KeyError):
        evaluation, selected = {}, "Unavailable"
    counts = pd.Series([item["risk_category"] for item in history]).value_counts() if history else pd.Series(dtype=int)
    cards = st.columns(4)
    cards[0].metric("Saved screenings", len(history))
    cards[1].metric("Model in use", selected)
    cards[2].metric("Demo training rows", evaluation.get("dataset", {}).get("rows", "—"))
    cards[3].metric("Risk groups", 4)
    st.markdown("### Recent activity")
    if history:
        table = pd.DataFrame([{"Time": row["created_at"][:19].replace("T", " "), "Risk group": row["risk_category"], "Model": row["result"].get("model_name", "—")} for row in history[:8]])
        st.dataframe(table, use_container_width=True, hide_index=True)
        if not counts.empty:
            chart_col, note_col = st.columns([1, 1.3])
            with chart_col:
                st.bar_chart(counts.rename_axis("Risk group"))
            with note_col:
                st.markdown("#### Current dataset")
                st.write("Saved records are shown only when the submitter opted in. This chart describes demo usage, not population health.")
    else:
        st.info("No saved screenings yet. Submit a test profile to populate this overview.")
    st.markdown('<div class="notice">This application provides educational risk grouping only. For urgent symptoms or health concerns, contact a qualified healthcare professional.</div>', unsafe_allow_html=True)


def show_screening() -> None:
    st.markdown('<div class="eyebrow">WORKSPACE / NEW SCREENING</div>', unsafe_allow_html=True)
    st.title("Enter a demo profile")
    st.caption("Use fictional values only. Fields are bounded to reject invalid inputs.")
    with st.form("screening_form"):
        st.markdown("#### Basic measures")
        a, b, c = st.columns(3)
        age = a.number_input("Age", min_value=18, max_value=120, value=35)
        temperature = b.number_input("Temperature (°C)", min_value=34.0, max_value=42.0, value=37.0, step=0.1)
        heart_rate = c.number_input("Heart rate (bpm)", min_value=30, max_value=220, value=78)
        d, e = st.columns(2)
        systolic_bp = d.number_input("Systolic blood pressure (mmHg)", min_value=60, max_value=260, value=120)
        spo2 = e.number_input("Oxygen saturation (SpO₂ %)", min_value=50, max_value=100, value=98)
        st.markdown("#### Reported symptoms")
        symptom_cols = st.columns(4)
        symptoms = {
            "fever": symptom_cols[0].checkbox("Fever"),
            "cough": symptom_cols[1].checkbox("Cough"),
            "breathlessness": symptom_cols[2].checkbox("Breathlessness"),
            "chest_pain": symptom_cols[3].checkbox("Chest pain"),
            "fatigue": symptom_cols[0].checkbox("Fatigue"),
            "headache": symptom_cols[1].checkbox("Headache"),
            "nausea": symptom_cols[2].checkbox("Nausea"),
        }
        notes = st.text_area("Optional non-identifying note", max_chars=1000, placeholder="Do not include names or contact information.")
        consent = st.checkbox("I consent to save this fictional demo record in local history.", value=True)
        submitted = st.form_submit_button("Run screening", type="primary")
    if submitted:
        if len(notes.strip()) > 1000:
            st.error("Notes must be 1,000 characters or fewer.")
            return
        payload = {
            "age": age, "temperature_c": temperature, "heart_rate": heart_rate,
            "systolic_bp": systolic_bp, "spo2": spo2,
            **{name: int(selected) for name, selected in symptoms.items()},
            "notes": notes.strip(), "consent_to_save": consent,
        }
        try:
            response = requests.post(f"{API_URL}/screen", json=payload, timeout=5)
            response.raise_for_status()
            st.session_state["latest_result"] = response.json()
            st.session_state["latest_input"] = payload
        except requests.Timeout:
            st.error("The screening request timed out. Please retry; no result was assumed.")
        except requests.HTTPError as error:
            detail = error.response.json().get("detail", "Invalid input") if error.response is not None else "Invalid input"
            st.error(f"Input/API validation failed: {detail}")
        except requests.RequestException:
            st.error("The backend API is unavailable. Start the backend service and retry.")
    if st.session_state.get("latest_result"):
        show_result(st.session_state["latest_result"])


def show_result(result: dict) -> None:
    st.markdown("### Screening result")
    if result.get("urgent_message"):
        st.error(result["urgent_message"])
    else:
        st.info("If you feel seriously unwell, seek professional medical advice regardless of this demo result.")
    st.metric("Model risk group", result["risk_category"])
    st.caption(f"Model: {result['model_name']} · Record: {result['screening_id'][:8]}")
    probabilities = result["probabilities"]
    st.markdown("#### Model score by group")
    st.bar_chart(pd.Series(probabilities, name="Model score"), y_label="Probability")
    st.markdown("#### Demo rule flags")
    for driver in result["drivers"]:
        st.write(f"- {driver['message']}")
    st.markdown("#### Precautionary note")
    st.write(result["precautionary_message"]["message"])
    st.caption(f"Copy source: {result['precautionary_message']['source']}")
    st.markdown(f'<div class="notice">{result["disclaimer"]}</div>', unsafe_allow_html=True)


def show_history() -> None:
    st.markdown('<div class="eyebrow">WORKSPACE / HISTORY</div>', unsafe_allow_html=True)
    st.title("Screening history")
    history = get_history()
    if not history:
        st.info("No consented records are available.")
        return
    st.dataframe(pd.DataFrame([{"Time": row["created_at"][:19].replace("T", " "), "ID": row["id"][:8], "Risk group": row["risk_category"], "Model": row["result"].get("model_name", "—")} for row in history]), use_container_width=True, hide_index=True)
    if st.session_state["role"] == "Reviewer" and st.button("Clear all local demo history", type="secondary"):
        try:
            response = requests.delete(f"{API_URL}/history", timeout=3)
            response.raise_for_status()
            st.success(f"Deleted {response.json()['deleted']} records.")
            st.rerun()
        except requests.RequestException:
            st.error("Could not clear history because the API is unavailable.")


def show_evaluation() -> None:
    st.markdown('<div class="eyebrow">WORKSPACE / MODEL EVALUATION</div>', unsafe_allow_html=True)
    st.title("Model evaluation")
    try:
        report = api_get("/evaluation")
    except requests.RequestException:
        st.error("Evaluation report unavailable. Start the backend service.")
        return
    st.markdown('<div class="notice">All reported metrics below are measured on held-out synthetic demo examples. They do not measure clinical accuracy.</div>', unsafe_allow_html=True)
    st.caption(f"Dataset: {report['dataset']['rows']} synthetic rows · {report['split']['strategy']} · Selected: {report['selected_model']}")
    metrics = pd.DataFrame([{key: row[key] for key in ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro"]} for row in report["models"]]).rename(columns={"model": "Model", "accuracy": "Accuracy", "precision_macro": "Macro precision", "recall_macro": "Macro recall", "f1_macro": "Macro F1"})
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    chosen = next(row for row in report["models"] if row["model"] == report["selected_model"])
    matrix = pd.DataFrame(chosen["confusion_matrix"], index=report["labels"], columns=report["labels"])
    st.markdown(f"#### Confusion matrix · {report['selected_model']}")
    figure, axis = plt.subplots(figsize=(7, 4.5))
    image = axis.imshow(matrix, cmap="YlGnBu")
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=25, ha="right")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    axis.set_xlabel("Predicted group")
    axis.set_ylabel("Synthetic reference group")
    for row_index in range(len(matrix.index)):
        for column_index in range(len(matrix.columns)):
            axis.text(column_index, row_index, matrix.iloc[row_index, column_index], ha="center", va="center", color="#183434")
    figure.colorbar(image, ax=axis, shrink=0.8)
    figure.tight_layout()
    st.pyplot(figure)
    st.markdown("#### Iteration notes")
    st.write("Version 1: bounded-depth Decision Tree baseline. Version 2: balanced Random Forest ensemble. Version 3: scaled RBF Support Vector Machine. The model with the highest held-out macro F1 is serialized and used for inference.")


def main() -> None:
    st.markdown('<div class="small-note">This educational application is not a medical device or source of diagnosis.</div>', unsafe_allow_html=True)
    if not st.session_state.get("user"):
        login_screen()
        return
    page = sidebar()
    if page == "Overview":
        show_overview()
    elif page == "New screening":
        show_screening()
    elif page == "History":
        show_history()
    else:
        show_evaluation()


if __name__ == "__main__":
    main()