# Movie Recommendation System

This project implements a user-based collaborative filtering recommender with optional item-based and SVD-based variants.

## Files
- recommender.py: core recommendation logic
- demo.py: sample demo using a small handcrafted dataset
- tests/test_recommender.py: regression tests
- requirements.txt: required Python dependencies

## Run locally
1. Install dependencies:
   pip install -r requirements.txt
2. Run the demo:
   python demo.py
3. Run tests:
   python -m unittest discover -s tests -v

## Data format
Use a CSV file with these columns:
- user_id
- movie_id
- rating
