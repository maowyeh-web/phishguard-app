import streamlit as st
import joblib
import pandas as pd
import re
from urllib.parse import urlparse


# =========================================================
# Load Saved Models
# =========================================================

tfidf = joblib.load("tfidf_vectorizer.pkl")
message_model = joblib.load("message_svm_model.pkl")
url_model = joblib.load("url_random_forest_model.pkl")


# =========================================================
# Extract URL From Message
# =========================================================

def extract_url(text):
    """
    Extract the first URL found inside a message.
    Supports URLs starting with:
    - http://
    - https://
    - www.
    """
    urls = re.findall(r'(https?://\S+|www\.\S+)', text)

    if len(urls) > 0:
        return urls[0]

    return None


# =========================================================
# Extract URL Features
# =========================================================

def extract_url_features(url):
    """
    Convert a URL into numerical features that match the
    features used during training of the URL model.
    """
    parsed_url = urlparse(url)

    sensitive_words = [
        "login", "secure", "account", "update", "verify",
        "bank", "password", "confirm", "signin", "payment"
    ]

    features = {
        "url_length": len(url),
        "valid_url": 1 if parsed_url.netloc != "" else 0,
        "at_symbol": 1 if "@" in url else 0,
        "sensitive_words_count": sum(word in url.lower() for word in sensitive_words),
        "path_length": len(parsed_url.path),
        "isHttps": 1 if parsed_url.scheme == "https" else 0,
        "nb_dots": url.count("."),
        "nb_hyphens": url.count("-"),
        "nb_and": url.lower().count("and"),
        "nb_or": url.lower().count("or"),
        "nb_www": url.lower().count("www"),
        "nb_com": url.lower().count("com"),
        "nb_underscore": url.count("_")
    }

    feature_columns = [
        "url_length",
        "valid_url",
        "at_symbol",
        "sensitive_words_count",
        "path_length",
        "isHttps",
        "nb_dots",
        "nb_hyphens",
        "nb_and",
        "nb_or",
        "nb_www",
        "nb_com",
        "nb_underscore"
    ]

    return pd.DataFrame([features], columns=feature_columns)


# =========================================================
# Final Prediction Function
# =========================================================

def predict_phishing_risk(message):
    """
    Analyze a user message using:
    1. Message text model
    2. URL model if a URL exists
    3. Final hybrid risk score
    """

    # -------------------------
    # 1. Message prediction
    # -------------------------
    message_tfidf = tfidf.transform([message])
    message_prediction = message_model.predict(message_tfidf)[0]

    if message_prediction == 1:
        message_result = "Spam / Suspicious"
        message_risk_score = 70
    else:
        message_result = "Ham / Normal"
        message_risk_score = 20

    # -------------------------
    # 2. Extract URL
    # -------------------------
    extracted_url = extract_url(message)

    # -------------------------
    # 3. URL prediction
    # -------------------------
    if extracted_url is not None:
        url_features = extract_url_features(extracted_url)
        url_prediction = url_model.predict(url_features)[0]

        if url_prediction == 1:
            url_result = "Phishing"
            url_risk_score = 90
        else:
            url_result = "Good"
            url_risk_score = 20

    else:
        url_result = "No URL Found"
        url_risk_score = 0

    # -------------------------
    # 4. Final risk score
    # -------------------------
    if extracted_url is not None:
        final_risk_score = (0.6 * message_risk_score) + (0.4 * url_risk_score)
    else:
        final_risk_score = message_risk_score

    # -------------------------
    # 5. Risk level
    # -------------------------
    if final_risk_score >= 70:
        risk_level = "High Risk"
    elif final_risk_score >= 40:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    return {
        "message_prediction": message_result,
        "extracted_url": extracted_url,
        "url_prediction": url_result,
        "final_risk_score": round(final_risk_score, 2),
        "risk_level": risk_level
    }


# =========================================================
# Streamlit Page Configuration
# =========================================================

st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="centered"
)


# =========================================================
# Streamlit User Interface
# =========================================================

st.title("🛡️ PhishGuard")
st.subheader("AI-Based Phishing Message and URL Detection System")

st.write(
    "This system analyzes a message and checks whether it contains suspicious "
    "or phishing indicators. If a URL exists, the system also analyzes the URL "
    "using a separate machine learning model."
)

st.markdown("---")

message_input = st.text_area(
    "Enter the message:",
    height=160,
    placeholder="Example: Your bank account is locked. Verify now: http://secure-bank-login.xyz/verify"
)

analyze_button = st.button("Analyze Message")


# =========================================================
# Display Results
# =========================================================

if analyze_button:
    if message_input.strip() == "":
        st.warning("Please enter a message first.")

    else:
        result = predict_phishing_risk(message_input)

        st.markdown("---")
        st.subheader("Analysis Result")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Message Prediction:**")
            st.info(result["message_prediction"])

        with col2:
            st.write("**URL Prediction:**")
            if result["url_prediction"] == "Phishing":
                st.error(result["url_prediction"])
            elif result["url_prediction"] == "Good":
                st.success(result["url_prediction"])
            else:
                st.info(result["url_prediction"])

        st.write("**Extracted URL:**")
        if result["extracted_url"] is not None:
            st.code(result["extracted_url"])
        else:
            st.write("No URL found in the message.")

        st.write("**Final Risk Score:**")
        st.progress(int(result["final_risk_score"]))
        st.write(f"{result['final_risk_score']} / 100")

        st.write("**Final Risk Level:**")

        if result["risk_level"] == "High Risk":
            st.error(f"🚨 {result['risk_level']}")
        elif result["risk_level"] == "Medium Risk":
            st.warning(f"⚠️ {result['risk_level']}")
        else:
            st.success(f"✅ {result['risk_level']}")

        st.markdown("---")

        st.caption(
            "Disclaimer: This system provides a risk indicator only. "
            "It should not be considered a final cybersecurity decision."
        )


# =========================================================
# Sidebar
# =========================================================

st.sidebar.title("About PhishGuard")

st.sidebar.write(
    "PhishGuard uses two machine learning components:"
)

st.sidebar.markdown(
    """
    **1. Message Model**
    - TF-IDF Vectorizer
    - SVM Classifier

    **2. URL Model**
    - URL Feature Extraction
    - Random Forest Classifier
    """
)

st.sidebar.markdown("---")

st.sidebar.write(
    "Risk score is calculated by combining message risk and URL risk."
)