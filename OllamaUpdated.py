import os
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Paths (adjust if your folder name is MoviesData)
MOVIES_PATH = "assets/MoviesDataset/movies_metadata.csv"
RATINGS_PATH = "assets/MoviesDataset/ratings.csv"
OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

# Load
movies = pd.read_csv(MOVIES_PATH, low_memory=False)
ratings = pd.read_csv(RATINGS_PATH)

# Clean column names
movies.columns = movies.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
ratings.columns = ratings.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

# Drop duplicates
movies = movies.drop_duplicates()
ratings = ratings.drop_duplicates()

# Convert types
movies["id"] = pd.to_numeric(movies.get("id"), errors="coerce")
movies["budget"] = pd.to_numeric(movies.get("budget"), errors="coerce")

# Fill missing values (median numeric, mode categorical) — on movies
for col in movies.select_dtypes(include=[np.number]).columns:
    movies[col] = movies[col].fillna(movies[col].median())

for col in movies.select_dtypes(exclude=[np.number]).columns:
    if movies[col].isna().any():
        mode_vals = movies[col].mode(dropna=True)
        fill_val = mode_vals.iloc[0] if len(mode_vals) else "unknown"
        movies[col] = movies[col].fillna(fill_val)

# Aggregate ratings
rating_agg = ratings.groupby("movieid")["rating"].agg(avg_rating="mean", rating_count="count").reset_index()

# Merge ratings into movies
# NOTE: This join may be imperfect; MovieLens movieid often needs links.csv to map to TMDB id.
merged = movies.merge(rating_agg, left_on="id", right_on="movieid", how="inner")

# Save merged output
merged.to_csv(os.path.join(OUTDIR, "cleaned_movies_merged.csv"), index=False)

# -------- Plot 1: Budget vs Avg Rating (scatter) --------
plot1 = merged.dropna(subset=["budget", "avg_rating"])
plt.figure()
plt.scatter(plot1["budget"], plot1["avg_rating"], s=10)
plt.xlabel("Budget")
plt.ylabel("Average Rating")
plt.title("Budget vs Average Rating")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "budget_vs_avg_rating.png"), dpi=300)
plt.close()

# -------- Plot 2: Top 10 Genres by Avg Rating (>=1000 total ratings) --------
def parse_genres(x):
    if pd.isna(x):
        return []
    try:
        val = ast.literal_eval(x)
        if isinstance(val, list):
            return [d.get("name") for d in val if isinstance(d, dict) and "name" in d]
    except Exception:
        pass
    return []

merged["genre_list"] = merged["genres"].apply(parse_genres)
g = merged.explode("genre_list").dropna(subset=["genre_list"])

genre_stats = (
    g.groupby("genre_list")
     .agg(avg_rating=("avg_rating", "mean"), total_ratings=("rating_count", "sum"))
     .reset_index()
)

genre_stats = genre_stats[genre_stats["total_ratings"] >= 1000]
top10 = genre_stats.sort_values("avg_rating", ascending=False).head(10)

plt.figure(figsize=(10, 5))
plt.bar(top10["genre_list"], top10["avg_rating"])
plt.xticks(rotation=45, ha="right")
plt.xlabel("Genre")
plt.ylabel("Average Rating")
plt.title("Top 10 Genres by Avg Rating (≥1000 total ratings)")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "top10_genres_by_avg_rating.png"), dpi=300)
plt.close()

print("Done.")
print("Saved:", os.path.join(OUTDIR, "cleaned_movies_merged.csv"))
print("Saved:", os.path.join(OUTDIR, "budget_vs_avg_rating.png"))
print("Saved:", os.path.join(OUTDIR, "top10_genres_by_avg_rating.png"))
