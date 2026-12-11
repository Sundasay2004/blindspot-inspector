import base64
import os

import requests
import streamlit as st

API_URL = os.getenv("BLINDSPOT_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="BlindSpot Inspector", page_icon="🔎", layout="wide")
st.title("BlindSpot Inspector")
st.caption("Visual anomaly detection · evidence-linked SOP retrieval · human review")

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    st.success("Model ready" if health["model_loaded"] else "API ready · train and load a model")
except requests.RequestException:
    st.error("API is not reachable. Start it with uvicorn blindspot_inspector.api:app --reload")

uploaded = st.file_uploader("Upload a product image", type=["png", "jpg", "jpeg", "bmp"])
if uploaded is not None and st.button("Inspect image", type="primary"):
    try:
        response = requests.post(f"{API_URL}/inspect", files={"file": (uploaded.name, uploaded.getvalue())}, timeout=120)
        if response.ok:
            st.session_state["report"] = response.json()
        else:
            st.error(response.json().get("detail", "Inspection request failed"))
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")

report = st.session_state.get("report")
if report:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Inspection result")
        st.metric("Decision", report["decision"].replace("_", " ").title())
        if report["anomaly_score"] is not None:
            st.metric("Anomaly score", f"{report['anomaly_score']:.4f}",
                      delta=f"threshold {report['threshold']:.4f}", delta_color="inverse")
        st.caption(f"Image quality: {'passed' if report['quality']['passed'] else 'rejected'}")
        if report["possible_shift"]:
            st.warning(f"Possible broad appearance shift: {report['broad_anomaly_fraction']:.0%} of the heatmap exceeds the calibrated normal threshold.")
        for reason in report["review_reasons"]:
            st.warning(reason)
    with right:
        st.subheader("Anomaly localization")
        if report["heatmap_png_base64"]:
            st.image(base64.b64decode(report["heatmap_png_base64"]), use_container_width=True)
        else:
            st.info("No heatmap: image did not pass the capture-quality gate.")

    st.subheader("Relevant SOP evidence")
    if report["evidence"]:
        for item in report["evidence"]:
            with st.expander(f"{item['source']} · {item['section']} · match {item['relevance']:.2f}"):
                st.write(item["excerpt"])
    else:
        st.info("No matching manual passage found. Add reviewed SOP documents under manuals/.")

    if report["decision"] in {"review", "anomaly_suspected"}:
        st.subheader("Human review")
        reviewer = st.text_input("Reviewer", value="Sundas Malik")
        note = st.text_area("Review note")
        columns = st.columns(3)
        for column, label, value in zip(
            columns,
            ["Confirm defect", "Mark false alarm", "Unclear"],
            ["confirmed_defect", "false_alarm", "unclear"],
        ):
            if column.button(label, key=value):
                result = requests.post(f"{API_URL}/feedback", json={
                    "inspection_id": report["inspection_id"], "decision": value,
                    "reviewer": reviewer, "note": note,
                }, timeout=10)
                st.success("Review saved" if result.ok else "Could not save review")
