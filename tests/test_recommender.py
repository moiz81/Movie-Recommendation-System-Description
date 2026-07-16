import tempfile
import unittest
from pathlib import Path

import pandas as pd

from recommender import build_user_item_matrix, get_recommendations, load_ratings_from_file, precision_at_k


class RecommenderTests(unittest.TestCase):
    def test_build_user_item_matrix(self):
        ratings = [
            (1, "A", 5),
            (1, "B", 4),
            (1, "C", 3),
            (2, "A", 4),
            (2, "B", 5),
            (2, "D", 2),
            (3, "C", 4),
            (3, "D", 5),
        ]

        matrix = build_user_item_matrix(ratings)

        self.assertEqual(matrix.shape, (3, 4))
        self.assertEqual(matrix.loc[1, "A"], 5)
        self.assertTrue(pd.isna(matrix.loc[1, "D"]))

    def test_get_recommendations_returns_unseen_movies(self):
        ratings = [
            (1, "A", 5),
            (1, "B", 4),
            (1, "C", 3),
            (2, "A", 4),
            (2, "B", 5),
            (2, "D", 2),
            (3, "C", 4),
            (3, "D", 5),
        ]

        matrix = build_user_item_matrix(ratings)
        recommendations = get_recommendations(1, matrix, top_n=1)

        self.assertEqual(recommendations[0][0], "D")
        self.assertGreater(recommendations[0][1], 0)

    def test_precision_at_k(self):
        recommendations = [("D", 4.2), ("A", 1.0)]
        relevant = ["D", "F"]

        score = precision_at_k(recommendations, relevant, k=2)

        self.assertAlmostEqual(score, 0.5)

    def test_load_ratings_from_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ratings.csv"
            pd.DataFrame(
                [(1, 101, 5), (1, 102, 4), (2, 101, 3)],
                columns=["user_id", "movie_id", "rating"],
            ).to_csv(path, index=False)

            ratings = load_ratings_from_file(path)

            self.assertEqual(len(ratings), 3)
            self.assertEqual(ratings[0][0], 1)


if __name__ == "__main__":
    unittest.main()
