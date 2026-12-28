"""Clean Streamlit app that loads the saved churn pipeline and predicts churn for one customer."""

import json
from pathlib import Path

import joblib
import pandas as pd
import shap
import streamlit as st

MODEL_PATH = Path("models/churn_pipeline.joblib")
METADATA_PATH = Path("models/model_metadata.json")

st.set_page_config(page_title="Customer Churn Prediction", layout="wide", initial_sidebar_state="collapsed")

HIGH_RISK_EXAMPLE = {
    "gender": "Female",
    "SeniorCitizen": "Yes",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 98.5,
    "TotalCharges": 197.0,
}

LOW_RISK_EXAMPLE = {
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 64,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 74.1,
    "TotalCharges": 4742.4,
}


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    explainer = shap.TreeExplainer(pipeline.named_steps["clf"])
    return pipeline, metadata, explainer


def prepare_input(customer_data: dict, input_features: list[str]) -> pd.DataFrame:
    df_in = pd.DataFrame([customer_data])[input_features].copy()
    df_in["TotalCharges"] = pd.to_numeric(df_in["TotalCharges"], errors="coerce")
    if int(customer_data["tenure"]) == 0:
        df_in["TotalCharges"] = float("nan")
    df_in["SeniorCitizen"] = df_in["SeniorCitizen"].replace({0: "No", 1: "Yes"})
    return df_in


PRETTY_NAMES = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "tenure": "Tenure",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "InternetService": "Internet service",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Contract",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
}


def format_feature_value(orig_feature: str, raw_row: pd.Series) -> str:
    label = PRETTY_NAMES.get(orig_feature, orig_feature)
    if orig_feature == "tenure":
        return f"{label}: {int(raw_row['tenure'])} months"
    if orig_feature == "MonthlyCharges":
        return f"{label}: ${float(raw_row['MonthlyCharges']):.2f}"
    if orig_feature == "TotalCharges":
        tc = raw_row["TotalCharges"]
        return f"{label}: missing (new customer)" if pd.isna(tc) else f"{label}: ${float(tc):.2f}"
    return f"{label}: {raw_row[orig_feature]}"


def effect_strength(abs_sv: float) -> str:
    if abs_sv >= 0.30:
        return "Strong"
    if abs_sv >= 0.15:
        return "Moderate"
    return "Slight"


def get_top_reasons(pipeline, explainer, df_in: pd.DataFrame, top_n: int = 3):
    prep = pipeline.named_steps["prep"]
    X_enc = prep.transform(df_in)
    feat_names = prep.get_feature_names_out()
    shap_vals = explainer(pd.DataFrame(X_enc, columns=feat_names)).values[0]

    raw_row = df_in.iloc[0]
    orig_features = list(df_in.columns)
    grouped_shap = {col: 0.0 for col in orig_features}

    for enc_name, sv in zip(feat_names, shap_vals):
        if enc_name in grouped_shap:
            grouped_shap[enc_name] += float(sv)
        else:
            orig_col = enc_name.split("_", 1)[0]
            grouped_shap[orig_col] = grouped_shap.get(orig_col, 0.0) + float(sv)

    items = [
        (format_feature_value(col, raw_row), sv, effect_strength(abs(sv)))
        for col, sv in grouped_shap.items()
        if abs(sv) >= 0.05
    ]
    raises = sorted([x for x in items if x[1] > 0], key=lambda x: x[1], reverse=True)[:top_n]
    lowers = sorted([x for x in items if x[1] < 0], key=lambda x: x[1])[:top_n]
    return raises, lowers


def apply_example(example: dict) -> None:
    for key, val in example.items():
        st.session_state[f"input_{key}"] = val


def reset_threshold(default_thresh: float) -> None:
    st.session_state["threshold"] = default_thresh


def init_session_state(default_thresh: float = 0.305) -> None:
    defaults = {
        "gender": "Female",
        "SeniorCitizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 6,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 510.0,
    }
    for key, val in defaults.items():
        if f"input_{key}" not in st.session_state:
            st.session_state[f"input_{key}"] = val
    if "threshold" not in st.session_state:
        st.session_state["threshold"] = default_thresh


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        #MainMenu,
        [data-testid="stToolbar"],
        [data-testid="stAppDeployButton"],
        [data-testid="stHeaderActionElements"],
        h1 a, h2 a, h3 a {
            display: none !important;
            visibility: hidden !important;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
            max-width: 1180px;
        }
        .white-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .prob-value {
            font-size: 2.5rem;
            font-weight: 700;
            color: #1F4E79;
            line-height: 1.1;
            margin: 0.25rem 0 0.5rem 0;
        }
        .risk-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        .risk-low { background-color: #DCFCE7; color: #15803D; border: 1px solid #BBF7D0; }
        .risk-medium { background-color: #FEF3C7; color: #B45309; border: 1px solid #FDE68A; }
        .risk-high { background-color: #FEE2E2; color: #B91C1C; border: 1px solid #FECACA; }
        .pred-line {
            font-size: 1.05rem;
            font-weight: 600;
            color: #1E293B;
            margin-top: 0.25rem;
        }
        .reason-heading {
            font-size: 0.92rem;
            font-weight: 600;
            color: #1F4E79;
            margin-bottom: 0.35rem;
        }
        .subtle-note {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()
    st.title("Customer Churn Prediction")
    st.caption("Python & AI Final Project — Binary Classification Pipeline")

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error("Model files not found in `models/`. Run `Telco_Customer_Churn_Binary_Classification.ipynb` first.")
        return

    pipeline, metadata, explainer = load_artifacts()
    default_thresh = float(metadata["optimal_threshold"])
    init_session_state(default_thresh)
    threshold = float(st.session_state["threshold"])

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        top_actions = st.columns([1.3, 1.0, 1.0], gap="small")
        predict_clicked = top_actions[0].button("Predict Churn", type="primary", use_container_width=True)
        top_actions[1].button(
            "High-Risk Example",
            on_click=apply_example,
            args=(HIGH_RISK_EXAMPLE,),
            use_container_width=True,
        )
        top_actions[2].button(
            "Low-Risk Example",
            on_click=apply_example,
            args=(LOW_RISK_EXAMPLE,),
            use_container_width=True,
        )

        tab_customer, tab_services, tab_billing = st.tabs(["Customer", "Services", "Billing"])

        with tab_customer:
            c1, c2 = st.columns(2)
            with c1:
                gender = st.selectbox("Gender", ["Female", "Male"], key="input_gender")
                senior = st.selectbox("Senior Citizen", ["No", "Yes"], key="input_SeniorCitizen")
            with c2:
                partner = st.selectbox("Partner", ["No", "Yes"], key="input_Partner")
                dependents = st.selectbox("Dependents", ["No", "Yes"], key="input_Dependents")

        with tab_services:
            s1, s2 = st.columns(2)
            with s1:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"], key="input_PhoneService")
                mult_options = ["No phone service"] if phone_service == "No" else ["No", "Yes"]
                if st.session_state["input_MultipleLines"] not in mult_options:
                    st.session_state["input_MultipleLines"] = mult_options[0]
                multiple_lines = st.selectbox("Multiple Lines", mult_options, key="input_MultipleLines")
                internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], key="input_InternetService")

            with s2:
                if internet_service == "No":
                    online_security = online_backup = device_protection = tech_support = streaming_tv = streaming_movies = "No internet service"
                    st.info("Internet add-ons set to `No internet service`.")
                else:
                    for addon in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
                        if st.session_state[f"input_{addon}"] not in ["No", "Yes"]:
                            st.session_state[f"input_{addon}"] = "No"
                    online_security = st.selectbox("Online Security", ["No", "Yes"], key="input_OnlineSecurity")
                    online_backup = st.selectbox("Online Backup", ["No", "Yes"], key="input_OnlineBackup")
                    device_protection = st.selectbox("Device Protection", ["No", "Yes"], key="input_DeviceProtection")
                    tech_support = st.selectbox("Tech Support", ["No", "Yes"], key="input_TechSupport")
                    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"], key="input_StreamingTV")
                    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"], key="input_StreamingMovies")

        with tab_billing:
            bl1, bl2 = st.columns(2)
            with bl1:
                tenure = st.slider("Tenure (Months)", 0, 72, key="input_tenure")
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="input_Contract")
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"], key="input_PaperlessBilling")
            with bl2:
                payment = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    key="input_PaymentMethod",
                )
                monthly_charges = st.number_input("Monthly Charges ($)", 15.0, 150.0, step=1.0, key="input_MonthlyCharges")
                total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, step=10.0, key="input_TotalCharges")

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    df_in = prepare_input(customer_data, metadata["input_features"])
    prob = float(pipeline.predict_proba(df_in)[0, 1])
    will_churn = prob >= threshold

    if prob >= 0.65:
        risk_tier, badge_cls = "High Risk", "risk-high"
    elif prob >= 0.35:
        risk_tier, badge_cls = "Medium Risk", "risk-medium"
    else:
        risk_tier, badge_cls = "Low Risk", "risk-low"

    pred_text = "Churn (Yes)" if will_churn else "Stay (No)"
    raises, lowers = get_top_reasons(pipeline, explainer, df_in, top_n=3)

    with right_col:
        st.markdown(
            f"""
            <div class="white-card">
                <div style="font-size:0.85rem; color:#64748B; font-weight:600; text-transform:uppercase; letter-spacing:0.04em;">
                    Churn Probability
                </div>
                <div class="prob-value">{prob * 100:.1f}%</div>
                <span class="risk-badge {badge_cls}">{risk_tier}</span>
                <div class="pred-line">Prediction (threshold {threshold:.3f}): {pred_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0))

        with st.container(border=True):
            st.markdown('<div class="reason-heading">Top reasons for this prediction</div>', unsafe_allow_html=True)
            r1, r2 = st.columns(2)
            with r1:
                st.markdown("**Raises risk**")
                if raises:
                    for label, _, strength in raises:
                        st.write(f"- {label} ({strength} effect)")
                else:
                    st.write("- No significant factors")
            with r2:
                st.markdown("**Lowers risk**")
                if lowers:
                    for label, _, strength in lowers:
                        st.write(f"- {label} ({strength} effect)")
                else:
                    st.write("- No significant factors")

        st.markdown('<div class="subtle-note">Educational demo, predictions are not certainties.</div>', unsafe_allow_html=True)

    with st.expander("Model details", expanded=False):
        d1, d2 = st.columns(2)
        d1.write(f"**Model:** {metadata['model_name']}")
        d2.write(f"**Test ROC-AUC:** {metadata['test_metrics_default_0_50']['roc_auc']:.4f}")
        s_col, b_col = st.columns([3, 1], vertical_alignment="bottom")
        s_col.slider(
            "Decision Threshold",
            min_value=0.100,
            max_value=0.800,
            step=0.005,
            format="%.3f",
            key="threshold",
        )
        b_col.button(
            f"Reset to {default_thresh:.3f}",
            on_click=reset_threshold,
            args=(default_thresh,),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
