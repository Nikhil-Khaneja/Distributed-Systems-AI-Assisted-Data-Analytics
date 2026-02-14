import os
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from pandasai import SmartDataframe
from pandasai.llm import OpenAI

# --------------------------------------------------
# Load environment variables (.env)
# --------------------------------------------------
load_dotenv()
OPENAI_KEY = os.getenv("sec_key")

if not OPENAI_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env file")

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
movies = pd.read_csv("a movies_metadata.csv", low_memory=False)
ratings = pd.read_csv("assets/MoviesDataset/ratings.csv")

print("\nDataset Loaded Successfully")
print(movies.head())

# --------------------------------------------------
# Basic Cleaning
# --------------------------------------------------
movies["release_date"] = pd.to_datetime(movies["release_date"], errors="coerce")
movies["release_year"] = movies["release_date"].dt.year
movies["runtime"] = pd.to_numeric(movies["runtime"], errors="coerce")
movies["budget"] = pd.to_numeric(movies["budget"], errors="coerce")

# Remove zero/invalid budgets
movies = movies[movies["budget"] > 0]

# --------------------------------------------------
# Prepare Ratings Aggregation
# --------------------------------------------------
avg_ratings = ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
avg_ratings.columns = ["movieId", "avg_rating", "rating_count"]

# IMPORTANT:
# If you have links.csv (recommended), use it to map movieId to tmdbId
# For now, assume movies['id'] aligns with ratings['movieId']
movies["id"] = pd.to_numeric(movies["id"], errors="coerce")
merged = movies.merge(avg_ratings, left_on="id", right_on="movieId", how="inner")

print("\nMerged dataset shape:", merged.shape)

# --------------------------------------------------
# Setup PandasAI
# --------------------------------------------------
llm = OpenAI(api_token=OPENAI_KEY)
sdf = SmartDataframe(merged, config={"llm": llm})

# ==================================================
# RESEARCH QUESTION 1
# Is budget associated with higher ratings?
# ==================================================

print("\n================ RQ1 =================\n")



response1 = sdf.chat("""
Research Question: Is movie budget associated with higher audience ratings?

1. Exclude movies with missing or zero budget.
2. Compute correlation between budget and avg_rating.
3. Summarize whether the relationship is weak, moderate, or strong.
4. Create a scatter plot of budget vs avg_rating.
5. Briefly interpret the visualization in 4-5 lines.
""")

print(response1)
# ==================================================
# RESEARCH QUESTION 2
# Which genres consistently receive higher ratings?
# ==================================================

print("\n================ RQ2 =================\n")


response2 = sdf.chat("""
Research Question: Which genres consistently receive higher ratings, and does rating volume influence the average rating?

1. Group movies by genre.
2. Calculate average avg_rating and total rating_count per genre.
3. Include only genres with at least 1000 total ratings.
4. Rank genres from highest to lowest average rating.
5. Create a bar chart of average rating by genre.
6. Explain whether rating volume appears to influence average rating.
""")

print(response2)

print("\nAnalysis Completed Successfully")
