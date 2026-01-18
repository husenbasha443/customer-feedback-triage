# ==================================================
# Customer Feedback Triage System
# Baseline Rules + Azure OpenAI
# ==================================================

# -----------------------------
# Import required libraries
# -----------------------------
import os
import json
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

    # Complaint rules
    if any(word in text for word in ["bad", "worst", "poor", "issue", "problem"]):
        category = "Complaint"
        urgency = "High"
        action = "Escalate"
        reasoning.append("Negative keywords detected")

    # Delay related complaints
    if any(word in text for word in ["delay", "late", "slow"]):
        category = "Complaint"
        urgency = "High"
        action = "Escalate"
        reasoning.append("Service delay mentioned")

    # Feature request rules
    if any(word in text for word in ["add", "feature", "request", "include"]):
        category = "Feature Request"
        urgency = "Medium"
        action = "Forward"
        reasoning.append("User requested a new feature")

    # Praise rules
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
            {
                "role": "user",
                "content": feedback
            }
        ],
        temperature=0
    )

    return json.loads(response.choices[0].message.content)

# ==================================================
# HYBRID TRIAGE (BASELINE → AI)
# ==================================================
def triage_feedback(feedback: str):
    baseline_result = baseline_triage(feedback)

    # Use baseline if confidence is high
    if baseline_result["confidence"] == "HIGH":
        baseline_result.pop("confidence")
        return baseline_result

    # Otherwise use Azure OpenAI
    return ai_triage(feedback)

# ==================================================
# MAIN EXECUTION
# ==================================================
if __name__ == "__main__":

    # Sample customer feedback
    feedback = (
        "The product quality is good, but delivery was late "
        "and customer support was slow."
    )

    # Run triage system
    result = triage_feedback(feedback)

    # Print structured output
    print(json.dumps(result, indent=2))
