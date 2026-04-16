import streamlit as st
import joblib
import pandas as pd

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# =========================
# Custom Styling
# =========================
st.markdown("""
<style>

/* Background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* Glass Effect Container */
.block-container {
    background: rgba(255, 255, 255, 0.05);
    padding: 2rem;
    border-radius: 15px;
    backdrop-filter: blur(10px);
}

/* Button */
.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 3em;
    font-size: 18px;
    font-weight: bold;
    background: linear-gradient(90deg, #ff416c, #ff4b2b);
    color: white;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(90deg, #ff4b2b, #ff416c);
}

/* Result Box */
.result-box {
    padding: 25px;
    border-radius: 12px;
    background: linear-gradient(135deg, #1f4037, #99f2c8);
    color: black;
    text-align: center;
    font-size: 26px;
    font-weight: bold;
    margin-top: 20px;
}

/* Expander */
[data-testid="stExpander"] {
    border-radius: 10px;
    border: 1px solid #444;
}

/* Labels */
label {
    font-size: 16px !important;
    font-weight: 500;
}

/* Progress bar */
[data-testid="stProgressBar"] > div > div {
    background-color: #00c6ff;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Load Model
# =========================
model = joblib.load('model/student_model.pkl')

# =========================
# Title (with glow effect)
# =========================
st.markdown("""
<h1 style='text-align: center; color: white; text-shadow: 0 0 10px #00c6ff;'>
🎓 Student Performance Predictor
</h1>
""", unsafe_allow_html=True)

st.markdown(
    "<p style='text-align: center;'>Predict exam performance using AI</p>",
    unsafe_allow_html=True
)

st.markdown("<br>", unsafe_allow_html=True)

# =========================
# Inputs
# =========================
col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider("📚 Study Hours", 1, 10)
    attendance = st.slider("📅 Attendance (%)", 50, 100)
    previous_score = st.slider("📊 Previous Score", 40, 100)

with col2:
    parent_education = st.selectbox(
        "🎓 Parent Education",
        ['high_school', 'bachelor', 'master']
    )

    family_income = st.selectbox(
        "💰 Family Income",
        ['low', 'medium', 'high']
    )

    internet_access = st.selectbox(
        "🌐 Internet Access",
        ['yes', 'no']
    )

# =========================
# Feature Engineering
# =========================
study_efficiency = previous_score / study_hours
attendance_study_interaction = attendance * study_hours

st.markdown("<br>", unsafe_allow_html=True)

# =========================
# Prediction
# =========================
if st.button("🚀 Predict Score"):

    input_df = pd.DataFrame({
        'study_hours': [study_hours],
        'attendance': [attendance],
        'parent_education': [parent_education],
        'family_income': [family_income],
        'internet_access': [internet_access],
        'previous_score': [previous_score],
        'study_efficiency': [study_efficiency],
        'attendance_study_interaction': [attendance_study_interaction]
    })

    prediction = model.predict(input_df)[0]

    # Result Display (Main Highlight)
    st.markdown(f"""
    <div class="result-box">
        🎯 Final Score<br>
        <span style="font-size:34px;">{prediction:.2f}</span>
    </div>
    """, unsafe_allow_html=True)

    # Progress Bar
    st.progress(min(int(prediction), 100))

    st.markdown("<br>", unsafe_allow_html=True)

    # Performance Feedback
    if prediction > 85:
        st.success("🔥 Excellent: Strong consistency and performance.")
    elif prediction > 60:
        st.warning("👍 Moderate: Can improve with better study habits.")
    else:
        st.error("⚠ Low: Needs focus on study and attendance.")

    # Improved AI Insight
    st.info(
        "🧠 AI Insight: Based on study habits, attendance, and past performance, the model predicts this score."
    )

    # Input Preview
    with st.expander("📋 View Input Data"):
        st.write(input_df)

# =========================
# Footer
# =========================
st.markdown("""
---
<p style='text-align: center;'>Built with ❤️ using Machine Learning & Streamlit</p>
""", unsafe_allow_html=True)