# ==================================================
# Streamlit UI - Customer Feedback Triage System
# ==================================================

# -----------------------------
# Import required libraries
# -----------------------------
import os
import json
import streamlit as st
from dotenv import load_dotenv
from openai import AzureOpenAI

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# Azure OpenAI configuration
# -----------------------------
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_MODEL = os.getenv("AZURE_OPENAI_MODEL")   # Deployment name
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

# -----------------------------
# Create Azure OpenAI client
# -----------------------------
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

# ==================================================
# BASELINE RULE-BASED TRIAGE
# ==================================================
def baseline_triage(feedback: str):
    text = feedback.lower()

    category = "Question"
    urgency = "Low"
    action = "Ignore"
    reasoning = []

    if any(word in text for word in ["bad", "worst", "poor", "issue", "problem"]):
        category = "Complaint"
        urgency = "High"
        action = "Escalate"
        reasoning.append("Negative keywords detected")

    if any(word in text for word in ["delay", "late", "slow"]):
        category = "Complaint"
        urgency = "High"
        action = "Escalate"
        reasoning.append("Service delay mentioned")

    if any(word in text for word in ["add", "feature", "request", "include"]):
        category = "Feature Request"
        urgency = "Medium"
        action = "Forward"
        reasoning.append("Feature request detected")

    if any(word in text for word in ["good", "excellent", "great", "awesome"]):
        category = "Praise"
        urgency = "Low"
        action = "Respond"
        reasoning.append("Positive feedback detected")

    confidence = "HIGH" if reasoning else "LOW"

    return {
        "category": category,
        "urgency_level": urgency,
        "suggested_action": action,
        "reasoning": reasoning,
        "confidence": confidence
    }

# ==================================================
# AZURE OPENAI TRIAGE
# ==================================================
def ai_triage(feedback: str):
    response = client.chat.completions.create(
        model=AZURE_OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a customer feedback triage system. "
                    "Return ONLY valid JSON with keys: "
                    "category, urgency_level, suggested_action, reasoning. "
                    "Categories: Complaint, Feature Request, Praise, Question. "
                    "Urgency Levels: Low, Medium, High. "
                    "Actions: Respond, Escalate, Ignore, Forward."
                )
            },
            {"role": "user", "content": feedback}
        ],
        temperature=0
    )

    return json.loads(response.choices[0].message.content)

# ==================================================
# HYBRID TRIAGE LOGIC
# ==================================================
def triage_feedback(feedback: str):
    baseline_result = baseline_triage(feedback)

    if baseline_result["confidence"] == "HIGH":
        baseline_result.pop("confidence")
        return baseline_result, "Baseline Rules"

    return ai_triage(feedback), "Azure OpenAI"

# ==================================================
# STREAMLIT UI
# ==================================================
st.set_page_config(page_title="Customer Feedback Triage System", layout="centered")

st.title("📩 Customer Feedback Triage System")
st.markdown("Classify and prioritize customer feedback using **Baseline Rules + Azure OpenAI**")

# Text input
feedback = st.text_area(
    "Enter customer feedback:",
    placeholder="Type customer feedback here...",
    height=150
)

# Analyze button
if st.button("Analyze Feedback"):
    if not feedback.strip():
        st.warning("Please enter customer feedback.")
    else:
        with st.spinner("Analyzing feedback..."):
            result, method_used = triage_feedback(feedback)

        # Display results
        st.subheader("🔍 Triage Result")
        st.write(f"**Method Used:** {method_used}")
        st.json(result)

        # Visual indicators
        st.subheader("📊 Summary")
        col1, col2, col3 = st.columns(3)

        col1.metric("Category", result["category"])
        col2.metric("Urgency", result["urgency_level"])
        col3.metric("Action", result["suggested_action"])
