from __future__ import annotations

import pandas as pd

from recommender import build_user_item_matrix, get_recommendations, precision_at_k


def load_sample_data() -> pd.DataFrame:
    data = [
        (1, "A", 5),
        (1, "B", 4),
        (1, "C", 3),
        (2, "A", 4),
        (2, "B", 5),
        (2, "D", 2),
        (3, "C", 4),
        (3, "D", 5),
        (4, "A", 2),
        (4, "E", 5),
    ]
    return pd.DataFrame(data, columns=["user_id", "movie_id", "rating"])


def main() -> None:
    ratings = load_sample_data()
    matrix = build_user_item_matrix([(row.user_id, row.movie_id, row.rating) for _, row in ratings.iterrows()])
    recommendations = get_recommendations(1, matrix, top_n=3)
    print("Top recommendations for user 1:")
    for movie, score in recommendations:
        print(f"- {movie}: {score:.2f}")

    precision = precision_at_k(recommendations, ["D"], k=3)
    print(f"Precision@3: {precision:.2f}")


if __name__ == "__main__":
    main()
