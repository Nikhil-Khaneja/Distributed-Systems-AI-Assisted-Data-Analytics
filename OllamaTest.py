import pandas as pd
import matplotlib.pyplot as plt

# Load assets/MoviesDataset/movies_metadata.csv and assets/MoviesDataset/ratings.csv
movies = pd.read_csv("assets/MoviesDataset/movies_metadata.csv")
ratings = pd.read_csv("assets/MoviesDataset/ratings.csv")

# Clean column names (lowercase, underscores)
movies.rename(columns=lambda x: x.strip().lower().replace(" ", "_"), inplace=True)
ratings.rename(columns=lambda x: x.strip().lower().replace(" ", "_"), inplace=True)

# Drop duplicates
movies.drop_duplicates(inplace=True)
ratings.drop_duplicates(inplace=True)

# Fill missing values (median for numeric, mode for categorical)
for col in movies.select_dtypes(include=[np.number]).columns:
    movies[col].fillna(movies[col].mean(), inplace=True)

for col in ratings.select_dtypes(include=[object]).columns:
    ratings[col].fillna(ratings[col].mode()[0], inplace=True)

# Create avg_rating and rating_count per movie from ratings
movies["avg_rating"] = ratings.groupby("movieId")["rating"].mean()
movies["rating_count"] = ratings.groupby("movieId")["rating"].count()

# Merge movies with ratings on movie id
merged = pd.merge(movies, ratings, on="movieId")

# Save outputs/cleaned_movies_merged.csv
merged.to_csv("outputs/cleaned_movies_merged.csv", index=False)

# Plot scatter plot budget vs avg_rating and bar chart of top 10 genres by avg_rating
plt.scatter(merged["budget"], merged["avg_rating"])
plt.xlabel("Budget")
plt.ylabel("Average Rating")
plt.title("Scatter Plot: Budget vs Average Rating")
plt.show()

genres = merged[merged["rating_count"] >= 1000]["genres"].value_counts().sort_values(ascending=False)[:10]
plt.bar(genres.index, genres.values)
plt.xlabel("Genre")
plt.ylabel("Average Rating")
plt.title("Bar Chart: Top 10 Genres by Average Rating (>=1000 ratings)")
plt.show()