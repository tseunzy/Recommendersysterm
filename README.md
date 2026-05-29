# Movie Recommendation System

This project builds a movie recommender with collaborative filtering and matrix factorization using Python, NumPy, Pandas, and TensorFlow.

The notebook loads MovieLens ratings data, converts users and movies into matrix indices, trains latent user and movie factors, reconstructs predicted ratings, and compares predicted scores with actual user ratings.

## Project Structure

- `recom_collabfilter.ipynb`: main notebook for data preparation, model training, prediction, and comparison
- `ml-latest-small/`: MovieLens small dataset files used by the notebook

## Dataset

The project uses the MovieLens small dataset, including:

- `ratings.csv`
- `movies.csv`
- supporting metadata files in `ml-latest-small/`

## Workflow

1. Load movie and ratings data with Pandas.
2. Create index mappings for users and movies.
3. Build the ratings matrix `Y` and the indicator matrix `R`.
4. Normalize ratings by subtracting each movie's mean rating.
5. Train user factors `W`, movie factors `X`, and bias term `b` with TensorFlow.
6. Reconstruct predicted ratings and add the movie mean back.
7. Clip predictions to the valid dataset rating range.
8. Compare predicted ratings with actual user ratings for a selected user.

## Model Details

The notebook uses matrix factorization with a regularized collaborative filtering cost function:

$$
J = \frac{1}{2} \sum \left((XW^T + b - Y) \odot R\right)^2 + \frac{\lambda}{2} \left(\sum X^2 + \sum W^2\right)
$$

Where:

- `X` is the movie feature matrix
- `W` is the user feature matrix
- `b` is the user bias term
- `Y` contains observed ratings
- `R` marks which ratings exist
- `\lambda` controls regularization

## Outputs

The notebook currently produces:

- training cost updates during optimization
- training RMSE on observed ratings
- clipped predicted ratings for all user-movie pairs
- a comparison table of predicted vs actual ratings for a chosen user

## Tech Stack

- Python
- Pandas
- NumPy
- TensorFlow / Keras
- Jupyter Notebook

## How to Run

1. Open `recom_collabfilter.ipynb` in Jupyter or VS Code.
2. Ensure the required packages are installed:
   - `pandas`
   - `numpy`
   - `tensorflow`
3. Run the notebook cells from top to bottom.

## Current Limitations

- Evaluation is based on training RMSE, not a separate test split.
- The notebook is designed for analysis and learning rather than production deployment.

## Future Improvements

- Add a train/test split for stronger evaluation
- Tune the number of latent features and regularization strength
- Add ranking metrics such as Precision@K or Recall@K
- Build a function for top-N movie recommendations
- Add visualizations for prediction quality and error patterns

## Purpose

This project is a hands-on implementation of a recommender system and a practical study of how collaborative filtering behaves on real rating data. It is useful for learning about recommendation pipelines, matrix factorization, and model evaluation.
