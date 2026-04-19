from flask import Flask, render_template, request
from model import train_model, predict_score
import re

app = Flask(__name__)

# Train model once when app starts
model, features = train_model()


def get_score_label(score):
    if score >= 75:
        return "High Viral Potential"
    elif score >= 50:
        return "Moderate Viral Potential"
    return "Needs Improvement"


def get_score_colour(score):
    if score >= 75:
        return "#22c55e"
    elif score >= 50:
        return "#f59e0b"
    return "#ef4444"


def clean_text(text):
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def normalise_title_length(title):
    """
    Try to keep title length in a model-friendly range.
    """
    title = clean_text(title)

    if len(title) < 40:
        if not title.endswith(("!", "?")):
            title += "!"
    if len(title) > 75:
        title = title[:75].rstrip()

    return title


def generate_title_candidates(title, tags, publish_hour):
    original = clean_text(title)
    tags_list = [t.strip() for t in str(tags).split("|") if t.strip()]

    keyword = tags_list[0].title() if tags_list else "Content"
    secondary_keyword = tags_list[1].title() if len(tags_list) > 1 and tags_list[1].strip().lower() != tags_list[0].strip().lower() else None

    candidates = []

    if original:
        candidates.append(original)

    base_topics = []
    if keyword:
        base_topics.append(keyword)
    if secondary_keyword:
        base_topics.append(secondary_keyword)

    topic_phrase = " and ".join(base_topics) if base_topics else "This Idea"

    if len(original.split()) < 5:
        candidates.extend([
            f"I Tried {keyword} for 24 Hours",
            f"The Truth About {keyword} in 2026",
            f"Top 5 {keyword} Mistakes You Must Avoid",
            f"Can {keyword} Actually Work?",
            f"{keyword} Challenge: What Really Happens?"
        ])
    else:
        candidates.extend([
            f"{original} - Results",
            f"{original} - What Really Happens?",
            f"{original}: Full Guide",
            f"The Truth About {original}",
        ])

    candidates.extend([
        f"I Tried {topic_phrase} for 24 Hours",
        f"Top 5 {keyword} Secrets You Need to Know",
        f"{keyword} Experiment: Surprising Results",
        f"{keyword} Explained in 5 Minutes",
        f"Why {keyword} Is Blowing Up Right Now",
        f"{keyword} Challenge - You Need to See This"
    ])

    cleaned_candidates = []
    seen = set()

    for candidate in candidates:
        candidate = normalise_title_length(candidate)
        lowered = candidate.lower()
        if 35 <= len(candidate) <= 75 and lowered not in seen:
            seen.add(lowered)
            cleaned_candidates.append(candidate)

    if not cleaned_candidates:
        cleaned_candidates = [normalise_title_length(original or f"I Tried {keyword} for 24 Hours")]

    return cleaned_candidates


def choose_best_title(title, tags, publish_hour):
    candidates = generate_title_candidates(title, tags, publish_hour)

    scored_candidates = []
    for candidate in candidates:
        candidate_score = predict_score(model, candidate, tags, publish_hour)
        scored_candidates.append((candidate, candidate_score))

    scored_candidates.sort(key=lambda x: x[1], reverse=True)

    best_title, best_score = scored_candidates[0]
    return best_title, best_score, scored_candidates[:5]


@app.route("/", methods=["GET", "POST"])
def home():
    score = None
    recommendations = []
    title_suggestion = None
    title_suggestion_score = None
    score_label = None
    score_colour = "#22c55e"
    score_width = "0%"
    top_candidates = []

    example_titles = [
        "gym video",
        "I Tried a 24 Hour Fitness Challenge",
        "The Truth About Cheap Tech in 2026",
        "Can This Study Method Actually Work?"
    ]

    selected_title = ""
    selected_tags = ""
    selected_publish_hour = 12

    if request.method == "POST":
        selected_title = request.form.get("title", "")
        selected_tags = request.form.get("tags", "")
        selected_publish_hour = int(request.form.get("publish_hour", 12))

        selected_title = clean_text(selected_title)
        selected_tags = clean_text(selected_tags)

        score = predict_score(model, selected_title, selected_tags, selected_publish_hour)
        score_label = get_score_label(score)
        score_colour = get_score_colour(score)
        score_width = f"{max(0, min(score, 100))}%"

        title_suggestion, title_suggestion_score, top_candidates = choose_best_title(
            selected_title, selected_tags, selected_publish_hour
        )

        # Recommendations
        if len(selected_title) < 40:
            recommendations.append("Use a longer, more descriptive title. Clearer titles tend to perform better.")
        if len(selected_title.split()) < 5:
            recommendations.append("Add more specific words so viewers immediately understand the video idea.")
        if "!" not in selected_title and "?" not in selected_title:
            recommendations.append("Try stronger emotional framing, such as a question or sharper hook.")
        if selected_publish_hour < 17 or selected_publish_hour > 21:
            recommendations.append("Try publishing between 17:00 and 21:00 for stronger performance potential.")
        if selected_tags.strip() == "":
            recommendations.append("Add relevant tags to improve discoverability and contextual matching.")
        elif len([t for t in selected_tags.split("|") if t.strip()]) < 3:
            recommendations.append("Use at least 3 focused tags to strengthen the content signal.")

        score_gap = round(title_suggestion_score - score, 2)
        if score_gap > 0:
            recommendations.append(f"Our best suggested title improves the model score by {score_gap} points.")
        elif score_gap == 0:
            recommendations.append("Your current title is already as strong as the best generated alternative.")
        else:
            recommendations.append("Your original title is stronger than the generated alternatives, so we kept your best-performing option.")

        if len(recommendations) == 0:
            recommendations.append("This idea already aligns well with strong-performing patterns in the dataset.")

    return render_template(
        "index.html",
        score=score,
        recommendations=recommendations,
        title_suggestion=title_suggestion,
        title_suggestion_score=title_suggestion_score,
        score_label=score_label,
        score_colour=score_colour,
        score_width=score_width,
        example_titles=example_titles,
        selected_title=selected_title,
        selected_tags=selected_tags,
        selected_publish_hour=selected_publish_hour,
        top_candidates=top_candidates
    )


if __name__ == "__main__":
    app.run(debug=True)