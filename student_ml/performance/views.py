import joblib
import numpy as np
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

# Load the trained regression model
model = joblib.load("performance/model.pkl")


# Real-life constraints: a day has 24 hours; excessive study is unhealthy and doesn't improve marks
MAX_STUDY_HOURS_PER_DAY = 12   # beyond this, diminishing returns / unhealthy
MIN_SLEEP_HOURS = 4            # below this is unhealthy
MAX_SLEEP_HOURS = 12           # realistic upper bound
HOURS_IN_DAY = 24


def classify_student(features: dict):
    """
    Rule-based classifier to flag unrealistic or unhealthy patterns.
    Enforces: study + sleep fits in 24h, study hours are realistic, sleep is in a healthy range.
    """
    hours = features["hours_studied"]
    prev = features["previous_scores"]
    sleep = features["sleep_hours"]
    papers = features["sample_papers"]

    reasons = []

    # Basic ranges
    if hours <= 0:
        reasons.append("hours_studied must be positive")
    if hours > MAX_STUDY_HOURS_PER_DAY:
        reasons.append(
            f"Studying more than {MAX_STUDY_HOURS_PER_DAY} hours per day is unrealistic and not associated with better performance"
        )
    if sleep < MIN_SLEEP_HOURS or sleep > MAX_SLEEP_HOURS:
        reasons.append(f"sleep_hours should be between {MIN_SLEEP_HOURS} and {MAX_SLEEP_HOURS} for a healthy pattern")
    if prev < 0 or prev > 100:
        reasons.append("previous_scores must be between 0 and 100")
    if papers < 0:
        reasons.append("sample_papers cannot be negative")

    # 24-hour day: study + sleep must leave room for the rest of life (meals, commute, etc.)
    if hours + sleep > HOURS_IN_DAY:
        reasons.append(
            f"hours_studied ({hours}) + sleep_hours ({sleep}) cannot exceed {HOURS_IN_DAY} (a day has only 24 hours)"
        )

    if reasons:
        return "abnormal", " / ".join(reasons)

    return "normal", "Pattern within expected study behaviour range."


@api_view(["POST"])
def predict_performance(request):
    data = request.data

    # Ensure all expected fields are present
    required_fields = [
        "hours_studied",
        "previous_scores",
        "extracurricular",
        "sleep_hours",
        "sample_papers",
    ]
    missing = [field for field in required_fields if field not in data]
    if missing:
        return Response(
            {
                "error": "Missing required fields.",
                "missing": missing,
            },
            status=status.HTTP_400_BAD_REQUEST,
        )

    # Convert and validate numeric types
    try:
        hours_studied = float(data["hours_studied"])
        previous_scores = float(data["previous_scores"])
        sleep_hours = float(data["sleep_hours"])
        sample_papers = int(data["sample_papers"])
        extracurricular = bool(data["extracurricular"])
    except (TypeError, ValueError):
        return Response(
            {
                "error": "Invalid data types for one or more fields. "
                "Expected numeric values for hours_studied, previous_scores, "
                "sleep_hours and sample_papers, plus a boolean for extracurricular."
            },
            status=status.HTTP_400_BAD_REQUEST,
        )

    # Build feature dict for classification and prediction
    feature_dict = {
        "hours_studied": hours_studied,
        "previous_scores": previous_scores,
        "extracurricular": extracurricular,
        "sleep_hours": sleep_hours,
        "sample_papers": sample_papers,
    }

    # Classify student as normal / abnormal based on hard rules
    category, reason = classify_student(feature_dict)

    # If abnormal, do not call the regression model – just return classification
    if category != "normal":
        return Response(
            {
                "category": category,
                "reason": reason,
                "predicted_performance_index": None,
            }
        )

    # Convert to model input array
    features = np.array(
        [
            [
                hours_studied,
                previous_scores,
                1 if extracurricular else 0,
                sleep_hours,
                sample_papers,
            ]
        ]
    )

    # Predict
    prediction = model.predict(features)[0]

    return Response(
        {
            "category": category,
            "reason": reason,
            "predicted_performance_index": round(float(prediction), 2),
        }
    )
