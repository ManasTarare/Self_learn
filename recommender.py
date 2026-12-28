"""Suggest lesson and quiz counts using the trained course recommendation model.

The model runs in the separate course-recommendation-api app (default http://127.0.0.1:8002).
If that app is not running, the standard size is used: 4 to 6 lessons and 5 questions.
"""
import os

import httpx

MIN_LESSONS = 3
MAX_LESSONS = 10  # longer courses take many minutes to write
MAX_QUESTIONS = 15
QUESTIONS_PER_QUIZ = 5  # the model predicts how many quizzes, not how many questions

# Broad subject categories the model was trained on.
CATEGORIES = [
    "Arts and Humanities: History", "Arts and Humanities: Music and Art", "Arts and Humanities: Philosophy",
    "Business: Business Essentials", "Business: Business Strategy", "Business: Entrepreneurship",
    "Business: Finance", "Business: Leadership and Management", "Business: Marketing",
    "Computer Science: Algorithms", "Computer Science: Computer Security and Networks",
    "Computer Science: Design and Product", "Computer Science: Mobile and Web Development",
    "Computer Science: Software Development", "Data Science: Data Analysis", "Data Science: Machine Learning",
    "Data Science: Probability and Statistics", "Health: Animal Health", "Health: Basic Science",
    "Health: Health Informatics", "Health: Healthcare Management", "Health: Nutrition", "Health: Patient Care",
    "Health: Psychology", "Health: Public Health", "Health: Research", "Information Technology: Cloud Computing",
    "Information Technology: Data Management", "Information Technology: Networking",
    "Information Technology: Security", "Information Technology: Support and Operations",
    "Language Learning: Learning English", "Language Learning: Other Languages", "Math and Logic: Math and Logic",
    "Personal Development: Personal Development", "Physical Science and Engineering: Chemistry",
    "Physical Science and Engineering: Electrical Engineering",
    "Physical Science and Engineering: Environmental Science and Sustainability",
    "Physical Science and Engineering: Mechanical Engineering",
    "Physical Science and Engineering: Physics and Astronomy",
    "Physical Science and Engineering: Research Methods", "Social Sciences: Economics",
    "Social Sciences: Education", "Social Sciences: Governance and Society", "Social Sciences: Law",
]
DEFAULT_CATEGORY = "Data Science: Machine Learning"


class RecommenderError(Exception):
    """The recommendation app could not give a suggestion. The message is safe to show the learner."""


def _whole(value, low, high, default):
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


def suggest_counts(level, size):
    """Return (lessons, quiz questions) predicted by the trained model.

    size is the course_size the LLM worked out from what the learner typed: subject, chapters, hours.
    """
    size = size if isinstance(size, dict) else {}
    subject = size.get("subject") if size.get("subject") in CATEGORIES else DEFAULT_CATEGORY
    request = {
        # These subject names come from the Coursera part of the training data.
        "provider": "Coursera", "depth_level": level, "category": subject,
        "num_chapters": _whole(size.get("chapters"), 1, 3, 2),
        "duration_hours": _whole(size.get("hours"), 1, 3, 2)}
    url = os.getenv("RECOMMENDER_URL", "http://127.0.0.1:8002").rstrip("/")
    try:
        response = httpx.post(f"{url}/predict", timeout=20, json=request)
        response.raise_for_status()
        data = response.json()
        videos, readings, quizzes = (int(data[k]) for k in ("total_videos", "total_readings", "total_quizzes"))
    except httpx.TransportError:
        raise RecommenderError("the course recommendation app isn't running") from None
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        raise RecommenderError("the course recommendation app couldn't make a prediction") from None
    print(f"[recommender] {request} -> {videos} videos, {readings} readings, {quizzes} quizzes")
    # Every course here has one quiz, so a prediction of 0 quizzes still gives 5 questions.
    return (max(MIN_LESSONS, min(MAX_LESSONS, videos + readings)),
            min(MAX_QUESTIONS, max(1, quizzes) * QUESTIONS_PER_QUIZ))
