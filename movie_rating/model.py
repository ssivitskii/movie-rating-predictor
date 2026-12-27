"""Features, training, evaluation and inference for the movie rating model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# IMDb genres of feature films (adult titles are excluded from the data).
GENRES = (
    "Action", "Adventure", "Animation", "Biography", "Comedy", "Crime", "Documentary", "Drama",
    "Family", "Fantasy", "Film-Noir", "History", "Horror", "Music", "Musical", "Mystery", "News",
    "Reality-TV", "Romance", "Sci-Fi", "Sport", "Talk-Show", "Thriller", "War", "Western",
)  # fmt: skip
FEATURES = (
    "year",
    "runtime",
    "n_genres",
    *(f"genre_{g}" for g in GENRES),
    "director_films",  # earlier films of the director(s) in the data
    "director_mean",  # their mean rating; NaN for a debut
)
DEFAULT_MODEL_PATH = Path("models/movie_rating_model.joblib")
SPLIT_YEAR = 2019  # train on films released before it, test on the rest
RANDOM_STATE = 42
MIN_YEAR = 1888
DIRECTOR_ID = re.compile(r"nm\d+")


@dataclass
class TrainResult:
    model: HistGradientBoostingRegressor  # refitted on all films after evaluation
    history: pd.DataFrame
    directors: pd.DataFrame
    n_train: int
    n_test: int
    baseline: dict[str, float]
    test: dict[str, float]
    test_by_history: dict[str, tuple[int, float]]  # group -> (films, MAE)


def director_history(movies: pd.DataFrame) -> pd.DataFrame:
    """One row per (film, director): the ratings available to describe a director's track record."""
    history = movies[["tconst", "year", "rating", "directors"]].dropna(subset=["directors"])
    history = history.assign(director=history["directors"].str.split(",")).explode("director")
    return history[["director", "tconst", "year", "rating"]].reset_index(drop=True)


def director_features(films: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Count and mean rating of the films that the directors of each film released in earlier years.

    Only films with a strictly earlier year are used, so a film never sees its own rating or the
    ratings of films released later. A film co-directed by several of the directors counts once.
    """
    pairs = films[["year", "directors"]].dropna(subset=["directors"])
    pairs = pairs.assign(director=pairs["directors"].str.split(",")).explode("director")
    pairs = pairs.rename_axis("film").reset_index()[["film", "year", "director"]]

    earlier = pairs.merge(history, on="director", suffixes=("", "_earlier"))
    earlier = earlier[earlier["year_earlier"] < earlier["year"]].drop_duplicates(["film", "tconst"])
    stats = earlier.groupby("film")["rating"].agg(["count", "mean"])

    out = pd.DataFrame(index=films.index)
    out["director_films"] = stats["count"].reindex(films.index, fill_value=0).astype(float)
    out["director_mean"] = stats["mean"].reindex(films.index)
    return out


def build_features(films: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix for films with columns year, runtime, genres (comma-separated) and directors."""
    dummies = films["genres"].fillna("").str.get_dummies(sep=",")
    X = pd.DataFrame(index=films.index)
    X["year"] = films["year"].astype(float)
    X["runtime"] = films["runtime"].astype(float)
    X["n_genres"] = dummies.sum(axis=1).astype(float)
    for genre in GENRES:
        X[f"genre_{genre}"] = dummies[genre].astype(float) if genre in dummies else 0.0
    X = X.join(director_features(films, history))
    return X[list(FEATURES)]


def build_model() -> HistGradientBoostingRegressor:
    # Fixed parameters: nothing is tuned on the test period.
    return HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=300, min_samples_leaf=40, early_stopping=False, random_state=RANDOM_STATE
    )


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def train(movies: pd.DataFrame, directors: pd.DataFrame, split_year: int = SPLIT_YEAR) -> TrainResult:
    """Evaluate on films released from `split_year` on, then refit on all films."""
    history = director_history(movies)
    X = build_features(movies, history)
    y = movies["rating"]
    is_train = (movies["year"] < split_year).to_numpy()
    if is_train.all() or not is_train.any():
        raise ValueError(f"Need films released both before and from {split_year}")

    model = build_model().fit(X[is_train], y[is_train])
    y_test = y[~is_train]
    pred = np.clip(model.predict(X[~is_train]), 1, 10)
    baseline = np.full(len(y_test), y[is_train].mean())

    has_history = (X.loc[~is_train, "director_films"] > 0).to_numpy()
    test_by_history = {
        name: (int(mask.sum()), mean_absolute_error(y_test[mask], pred[mask]))
        for name, mask in (("with earlier films", has_history), ("debut or unknown director", ~has_history))
        if mask.any()
    }

    return TrainResult(
        model=build_model().fit(X, y),
        history=history,
        directors=directors,
        n_train=int(is_train.sum()),
        n_test=int((~is_train).sum()),
        baseline=_metrics(y_test, baseline),
        test=_metrics(y_test, pred),
        test_by_history=test_by_history,
    )


def save(result: TrainResult, path: Path = DEFAULT_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": result.model, "history": result.history, "directors": result.directors}, path)


def load(path: Path = DEFAULT_MODEL_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python -m movie_rating train` first.")
    return joblib.load(path)


def resolve_director(bundle: dict, director: str) -> str:
    """Return the IMDb id (nm...) of a director in the data given by id or by exact name."""
    directors = bundle["directors"]
    director = director.strip()
    if DIRECTOR_ID.fullmatch(director):
        matches = directors[directors["director"] == director]
    else:
        matches = directors[directors["name"].str.casefold() == director.casefold()]
    if matches.empty:
        raise ValueError(
            f"Director {director!r} has no films in the data; check the spelling or the IMDb id, "
            "or leave the director out for a debut"
        )
    if len(matches) > 1:
        counts = bundle["history"]["director"].value_counts()
        options = ", ".join(f"{d} (films in data: {counts.get(d, 0)})" for d in matches["director"])
        raise ValueError(f"Several directors are named {director!r}: {options}. Pass the IMDb id instead")
    return matches["director"].iloc[0]


def predict_rating(
    bundle: dict, *, year: int, genres: list[str], runtime: float, directors: list[str] = ()
) -> tuple[float, pd.Series]:
    """Predict the IMDb rating of one film.

    `directors` are IMDb ids or exact names. Returns the rating and the film's feature row.
    """
    if not MIN_YEAR <= year <= 2100:
        raise ValueError(f"year must be between {MIN_YEAR} and 2100, got {year}")
    if not (np.isfinite(runtime) and runtime > 0):
        raise ValueError(f"runtime must be a positive number of minutes, got {runtime}")
    if not genres:
        raise ValueError("Give at least one genre")
    unknown = sorted(set(genres) - set(GENRES))
    if unknown:
        raise ValueError(f"Unknown genres {unknown}; choose from {', '.join(GENRES)}")

    ids = [resolve_director(bundle, d) for d in directors]
    film = pd.DataFrame(
        {
            "year": [year],
            "runtime": [float(runtime)],
            "genres": [",".join(genres)],
            "directors": [",".join(ids) or None],
        }
    )
    X = build_features(film, bundle["history"])
    rating = float(np.clip(bundle["model"].predict(X)[0], 1, 10))
    return rating, X.iloc[0]
