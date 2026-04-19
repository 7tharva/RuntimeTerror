import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def load_and_prepare_data():
    # Load datasets
    us = pd.read_csv("data/US_Trending.csv")
    gb = pd.read_csv("data/GB_Trending.csv")
    ca = pd.read_csv("data/CA_Trending.csv")
    br = pd.read_csv("data/BR_Trending.csv")
    de = pd.read_csv("data/DE_Trending.csv")
    fr = pd.read_csv("data/FR_Trending.csv")
    ind = pd.read_csv("data/IN_Trending.csv")
    jp = pd.read_csv("data/JP_Trending.csv")
    kr = pd.read_csv("data/KR_Trending.csv")
    mx = pd.read_csv("data/MX_Trending.csv")
    ru = pd.read_csv("data/RU_Trending.csv")

    # Add country labels
    us["country"] = "US"
    gb["country"] = "GB"
    ca["country"] = "CA"
    br["country"] = "BR"
    de["country"] = "DE"
    fr["country"] = "FR"
    ind["country"] = "IN"
    jp["country"] = "JP"
    kr["country"] = "KR"
    mx["country"] = "MX"
    ru["country"] = "RU"


    # Combine
    df = pd.concat([us, gb, ca, br, de, fr, ind, jp, kr, mx, ru], ignore_index=True)

    # Fill missing values
    df["title"] = df["title"].fillna("")
    df["tags"] = df["tags"].fillna("")
    df["description"] = df["description"].fillna("")
    df["channel_title"] = df["channel_title"].fillna("unknown")

    # Convert datetime
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")

    # Drop duplicates
    df = df.drop_duplicates()

    # Feature engineering
    df["title_length"] = df["title"].apply(len)
    df["title_word_count"] = df["title"].apply(lambda x: len(str(x).split()))
    df["has_number"] = df["title"].str.contains(r"\d", regex=True).astype(int)
    df["exclamation_count"] = df["title"].str.count("!")
    df["question_count"] = df["title"].str.count(r"\?")
    df["upper_ratio"] = df["title"].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / max(len(str(x)), 1)
    )

    df["tag_count"] = df["tags"].apply(
        lambda x: 0 if str(x) == "[none]" else len(str(x).split("|"))
    )

    df["publish_hour"] = df["publish_time"].dt.hour
    df["publish_day"] = df["publish_time"].dt.dayofweek
    df["is_weekend"] = df["publish_day"].isin([5, 6]).astype(int)

    channel_counts = df["channel_title"].value_counts()
    df["channel_video_count"] = df["channel_title"].map(channel_counts)

    # Define viral target
    threshold = df["views"].quantile(0.75)
    df["is_viral"] = (df["views"] >= threshold).astype(int)

    # Keep only rows with usable model features
    features = [
        "title_length",
        "title_word_count",
        "has_number",
        "exclamation_count",
        "question_count",
        "upper_ratio",
        "tag_count",
        "publish_hour",
        "is_weekend",
        "channel_video_count"
    ]

    df = df.dropna(subset=features + ["is_viral"])

    return df, features


def train_model():
    df, features = load_and_prepare_data()

    X = df[features]
    y = df["is_viral"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    return model, features


def make_input_features(title, tags, publish_hour, channel_video_count=100):
    title = str(title)
    tags = str(tags)

    input_data = {
        "title_length": len(title),
        "title_word_count": len(title.split()),
        "has_number": int(bool(__import__("re").search(r"\d", title))),
        "exclamation_count": title.count("!"),
        "question_count": title.count("?"),
        "upper_ratio": sum(1 for c in title if c.isupper()) / max(len(title), 1),
        "tag_count": 0 if tags == "[none]" or tags.strip() == "" else len(tags.split("|")),
        "publish_hour": int(publish_hour),
        "is_weekend": 0,   # keep simple for now
        "channel_video_count": channel_video_count
    }

    return pd.DataFrame([input_data])


def predict_score(model, title, tags, publish_hour, channel_video_count=100):
    input_df = make_input_features(title, tags, publish_hour, channel_video_count)
    raw_probability = model.predict_proba(input_df)[0][1]

    # Convert raw probability into a more user-friendly product score
    # while keeping ordering mostly intact.
    boosted_score = 15 + (raw_probability ** 0.65) * 85

    return round(min(boosted_score, 99), 1)


if __name__ == "__main__":
    model, features = train_model()

    sample_score = predict_score(
        model,
        title="24 Hour Fitness Challenge!",
        tags="fitness|challenge|viral",
        publish_hour=19
    )

    print("Sample Virality Score:", sample_score)