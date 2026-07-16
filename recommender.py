from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple, Union

import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


Rating = Tuple[int, str, float]


def load_ratings_from_file(path: Union[str, Path]) -> List[Rating]:
    """Load ratings from a CSV file with user_id, movie_id, and rating columns."""
    data = pd.read_csv(path)
    required_columns = {"user_id", "movie_id", "rating"}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    rows = []
    for _, row in data.iterrows():
        rows.append((int(row["user_id"]), str(row["movie_id"]), float(row["rating"])))
    return rows


def build_user_item_matrix(ratings: Sequence[Rating]) -> pd.DataFrame:
    """Create a user-item matrix from a sequence of (user_id, movie_id, rating)."""
    rows = pd.DataFrame(ratings, columns=["user_id", "movie_id", "rating"])
    rows["rating"] = rows["rating"].astype(float)
    matrix = rows.pivot_table(index="user_id", columns="movie_id", values="rating")
    return matrix.astype(float)


def _user_similarity(matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute cosine similarity between users using centered ratings."""
    centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0)
    similarity = cosine_similarity(centered)
    return pd.DataFrame(similarity, index=matrix.index, columns=matrix.index)


def _item_similarity(matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute cosine similarity between movies using centered ratings."""
    centered = matrix.T.sub(matrix.T.mean(axis=1), axis=0).fillna(0)
    similarity = cosine_similarity(centered)
    return pd.DataFrame(similarity, index=matrix.columns, columns=matrix.columns)


def get_recommendations(user_id: int, matrix: pd.DataFrame, top_n: int = 5) -> List[Tuple[str, float]]:
    """Recommend unseen movies for a user using user-based collaborative filtering."""
    if user_id not in matrix.index:
        raise KeyError(f"User {user_id} not found")

    user_ratings = matrix.loc[user_id]
    seen_movies = user_ratings.dropna().index.tolist()
    similarity_scores = _user_similarity(matrix).loc[user_id].drop(labels=user_id)

    recommendations: List[Tuple[str, float]] = []
    for movie in matrix.columns:
        if movie in seen_movies:
            continue

        weighted_score = 0.0
        total_weight = 0.0
        for other_user, weight in similarity_scores.items():
            rating = matrix.loc[other_user, movie]
            if pd.isna(rating):
                continue
            weighted_score += weight * rating
            total_weight += abs(weight)

        if total_weight == 0:
            continue

        recommendations.append((movie, weighted_score / total_weight))

    recommendations.sort(key=lambda item: item[1], reverse=True)
    return recommendations[:top_n]


def get_item_based_recommendations(user_id: int, matrix: pd.DataFrame, top_n: int = 5) -> List[Tuple[str, float]]:
    """Recommend unseen movies using item-based collaborative filtering."""
    if user_id not in matrix.index:
        raise KeyError(f"User {user_id} not found")

    user_ratings = matrix.loc[user_id]
    seen_movies = user_ratings.dropna().index.tolist()
    item_similarities = _item_similarity(matrix)

    recommendations: List[Tuple[str, float]] = []
    for movie in matrix.columns:
        if movie in seen_movies:
            continue

        weighted_score = 0.0
        total_weight = 0.0
        for rated_movie, rating in user_ratings.dropna().items():
            similarity = item_similarities.loc[rated_movie, movie]
            if pd.isna(similarity):
                continue
            weighted_score += similarity * rating
            total_weight += abs(similarity)

        if total_weight == 0:
            continue

        recommendations.append((movie, weighted_score / total_weight))

    recommendations.sort(key=lambda item: item[1], reverse=True)
    return recommendations[:top_n]


def get_svd_recommendations(user_id: int, matrix: pd.DataFrame, top_n: int = 5) -> List[Tuple[str, float]]:
    """Recommend movies using a simple SVD-based approximation of the user-item matrix."""
    if user_id not in matrix.index:
        raise KeyError(f"User {user_id} not found")

    filled_matrix = matrix.fillna(0)
    component_count = min(2, min(filled_matrix.shape) - 1)
    if component_count < 1:
        return []

    svd = TruncatedSVD(n_components=component_count, random_state=42)
    transformed = svd.fit_transform(filled_matrix)
    reconstructed = transformed @ svd.components_
    predicted_scores = pd.DataFrame(reconstructed, index=matrix.index, columns=matrix.columns)

    seen_movies = matrix.loc[user_id].dropna().index.tolist()
    recommendations = [
        (movie, predicted_scores.loc[user_id, movie])
        for movie in matrix.columns
        if movie not in seen_movies
    ]
    recommendations.sort(key=lambda item: item[1], reverse=True)
    return recommendations[:top_n]


def precision_at_k(recommendations: Sequence[Tuple[str, float]], relevant_movies: Iterable[str], k: int = 5) -> float:
    """Compute precision@k for a list of recommendations."""
    top_k = recommendations[:k]
    relevant_set = set(relevant_movies)
    hits = sum(1 for movie, _ in top_k if movie in relevant_set)
    return hits / min(k, len(top_k)) if top_k else 0.0
