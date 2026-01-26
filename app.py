import streamlit as st
from predict import predict_news

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detector")
st.write(
    "Paste a **full news article** below. "
)
st.caption(
    "This model mostly focuses on linguistic patterns rather than fact checking"
)

user_input = st.text_area(
    "Paste the news article here",
    height=300,
    placeholder="Enter a news article"
)

if st.button("Analyze"):
    try:
        result = predict_news(user_input)

        if result["label"] == "UNCERTAIN":
            st.warning(
                f"⚠️ Prediction: UNCERTAIN\n\n"
                f"Confidence: {result['confidence']}%\n\n"
                "The article is ambiguous"
            )

        elif result["confidence"] >= 90:
            st.success(
                f"✅ Prediction: {result['label']}\n\n"
                f"Confidence: {result['confidence']}% (High confidence)"
            )

        else:
            st.info(
                f"ℹ️ Prediction: {result['label']}\n\n"
                f"Confidence: {result['confidence']}% (Moderate confidence)"
            )

    except Exception as e:
        st.error(f"Error: {str(e)}")
