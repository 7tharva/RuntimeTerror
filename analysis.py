import pandas as pd

# Load multiple countries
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
ind["country"] = "IN"
de["country"] = "DE"
fr["country"] = "FR"
jp["country"] = "JP"
kr["country"] = "KR"
mx["country"] = "MX"
ru["country"] = "RU"

# Combine datasets
df = pd.concat([us, gb, ca, br, ind, de, fr, jp, kr, mx, ru], ignore_index=True)

# Basic checks
print(df.shape)
print(df["country"].value_counts())

# Clean missing values
df["title"] = df["title"].fillna("")
df["tags"] = df["tags"].fillna("")
df["description"] = df["description"].fillna("")

# Convert publish_time
df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")

# Remove duplicates
df = df.drop_duplicates()

print("After cleaning:", df.shape)

# TITLE FEATURES
df["title_length"] = df["title"].apply(len)
df["title_word_count"] = df["title"].apply(lambda x: len(x.split()))
df["has_number"] = df["title"].str.contains(r"\d", regex=True).astype(int)
df["exclamation_count"] = df["title"].str.count("!")
df["question_count"] = df["title"].str.count(r"\?")
df["upper_ratio"] = df["title"].apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))

# TAG FEATURES
df["tag_count"] = df["tags"].apply(lambda x: 0 if x == "[none]" else len(x.split("|")))

# TIME FEATURES
df["publish_hour"] = df["publish_time"].dt.hour
df["publish_day"] = df["publish_time"].dt.dayofweek
df["is_weekend"] = df["publish_day"].isin([5, 6]).astype(int)

# CHANNEL SIZE (proxy)
channel_counts = df["channel_title"].value_counts()
df["channel_video_count"] = df["channel_title"].map(channel_counts)

print(df.head())

threshold = df["views"].quantile(0.75)
df["is_viral"] = (df["views"] >= threshold).astype(int)

print("Viral distribution:")
print(df["is_viral"].value_counts())
