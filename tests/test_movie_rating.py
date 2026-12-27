"""Tests run offline on small synthetic files in the IMDb TSV format."""

import gzip

import numpy as np
import pandas as pd
import pytest

from movie_rating import data
from movie_rating import model as m
from movie_rating.__main__ import main

NA = "\\N"


def write_tsv(path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for row in rows:
            f.write("\t".join(str(v) for v in row) + "\n")


def write_raw(raw_dir, basics, ratings, crew, names):
    raw_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(
        raw_dir / "title.basics.tsv.gz",
        ["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "endYear", "runtimeMinutes", "genres"],
        basics,
    )
    write_tsv(raw_dir / "title.ratings.tsv.gz", ["tconst", "averageRating", "numVotes"], ratings)
    write_tsv(raw_dir / "title.crew.tsv.gz", ["tconst", "directors", "writers"], crew)
    write_tsv(raw_dir / "name.basics.tsv.gz", ["nconst", "primaryName", "birthYear"], names)


def synthetic_raw(raw_dir, n=600, seed=0):
    """Films whose rating is driven by the director's skill, as in real data."""
    rng = np.random.default_rng(seed)
    skill = {f"nm{i}": rng.normal(0, 1) for i in range(40)}
    basics, ratings, crew = [], [], []
    for i in range(n):
        director = f"nm{rng.integers(40)}"
        year = int(rng.integers(1990, 2025))
        rating = float(np.clip(6.5 + skill[director] + rng.normal(0, 0.3), 1, 10))
        basics.append([f"tt{i}", "movie", f"Film {i}", f"Film {i}", 0, year, NA, int(rng.integers(80, 160)), "Drama"])
        ratings.append([f"tt{i}", f"{rating:.1f}", 5000])
        crew.append([f"tt{i}", director, NA])
    names = [[d, "Same Name" if d in ("nm1", "nm2") else f"Director {d}", NA] for d in skill]
    write_raw(raw_dir, basics, ratings, crew, names)


def test_build_dataset_keeps_rated_feature_films(tmp_path):
    basics = [
        ["tt1", "movie", 'He said "hi', "x", 0, 2001, NA, 120, "Drama,Crime"],  # unbalanced quote in title
        ["tt2", "tvSeries", "Show", "Show", 0, 2001, 2005, 45, "Drama"],
        ["tt3", "movie", "Few votes", "x", 0, 2002, NA, 90, "Comedy"],
        ["tt4", "movie", "Adult", "x", 1, 2003, NA, 90, "Adult"],
        ["tt5", "movie", "No year", "x", 0, NA, NA, 90, "Drama"],
        ["tt6", "movie", "No runtime", "x", 0, 2004, NA, NA, NA],
        ["tt7", "movie", "Incomplete year", "x", 0, 2025, NA, 100, "Drama"],
    ]
    ratings = [["tt1", 7.5, 2000], ["tt2", 8.0, 9000], ["tt3", 6.0, 999], ["tt4", 5.0, 5000], ["tt5", 6.0, 5000], ["tt6", 6.5, 1000], ["tt7", 9.0, 3000]]
    crew = [["tt1", "nm1,nm2", NA], ["tt6", NA, NA], ["tt7", "nm4", NA]]
    names = [["nm1", "First Director", NA], ["nm2", "Second Director", NA], ["nm3", "Actor", NA], ["nm4", "Late", NA]]
    write_raw(tmp_path, basics, ratings, crew, names)

    movies, directors = data.build_dataset(tmp_path, last_year=2024)

    assert movies["tconst"].tolist() == ["tt1", "tt6"]
    first = movies.iloc[0]
    assert (first["title"], first["year"], first["runtime"], first["genres"], first["directors"]) == (
        'He said "hi', 2001, 120.0, "Drama,Crime", "nm1,nm2"
    )
    assert movies.iloc[1][["runtime", "genres", "directors"]].isna().all()
    assert directors["director"].tolist() == ["nm1", "nm2"]


def test_director_history_uses_only_earlier_films():
    movies = pd.DataFrame(
        {
            "tconst": ["a", "b", "c", "d", "e"],
            "year": [2000, 2001, 2001, 2003, 2003],
            "rating": [8.0, 6.0, 4.0, 5.0, 9.0],
            "directors": ["nm1", "nm1,nm2", "nm2", "nm1,nm2", None],
        }
    )
    features = m.director_features(movies, m.director_history(movies))

    assert features["director_films"].tolist() == [0, 1, 0, 3, 0]
    # Same-year films are not "earlier"; the co-directed film "b" counts once for "d".
    assert features["director_mean"].iloc[1] == 8.0
    assert features["director_mean"].iloc[3] == pytest.approx((8.0 + 6.0 + 4.0) / 3)
    assert features[["director_mean"]].iloc[[0, 2, 4]].isna().all().all()


def test_build_features_genres():
    films = pd.DataFrame({"year": [2000, 2001], "runtime": [100.0, np.nan], "genres": ["Drama,Unknown", None], "directors": [None, None]})
    X = m.build_features(films, m.director_history(pd.DataFrame(columns=["tconst", "year", "rating", "directors"])))

    assert list(X.columns) == list(m.FEATURES)
    assert X["genre_Drama"].tolist() == [1, 0]
    assert X["n_genres"].tolist() == [2, 0]
    assert np.isnan(X["runtime"].iloc[1])


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    raw = tmp_path_factory.mktemp("data") / "raw"
    synthetic_raw(raw)
    return data.build_dataset(raw)


def test_model_beats_baseline_on_future_films(synthetic):
    result = m.train(*synthetic, split_year=2018)
    assert result.test["MAE"] < 0.8 * result.baseline["MAE"]
    assert result.n_train + result.n_test == len(synthetic[0])


def test_split_year_outside_data(synthetic):
    with pytest.raises(ValueError):
        m.train(*synthetic, split_year=1900)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"year": 1800},
        {"runtime": -5},
        {"runtime": float("nan")},
        {"genres": []},
        {"genres": ["Drma"]},
        {"directors": ["Nobody"]},
        {"directors": ["nm999"]},  # well-formed id that is not in the data
        {"directors": ["Same Name"]},
    ],
)
def test_predict_rejects_invalid_input(synthetic, kwargs):
    bundle = {"model": None, "history": m.director_history(synthetic[0]), "directors": synthetic[1]}
    with pytest.raises(ValueError):
        m.predict_rating(bundle, **{"year": 2025, "genres": ["Drama"], "runtime": 100, **kwargs})


def test_cli_prepare_train_predict(tmp_path, capsys):
    data_dir, model_path = tmp_path / "data", tmp_path / "model.joblib"
    synthetic_raw(data_dir / "raw")  # present raw files are not downloaded again
    assert main(["--data-dir", str(data_dir), "--model-path", str(model_path), "train"]) == 0
    assert (data_dir / data.MOVIES_FILE).exists() and model_path.exists()
    assert "Gradient boosting" in capsys.readouterr().out

    movies, _ = data.load_dataset(data_dir)
    films = movies[movies["directors"] == "nm0"]
    common = ["--model-path", str(model_path), "predict", "--year", "2030", "--genres", "Drama", "--runtime", "100"]
    assert main([*common, "--director", "Director nm0"]) == 0
    out = capsys.readouterr().out
    assert f"Director history: {len(films)} earlier films, mean rating {films['rating'].mean():.1f}" in out
    rating = float(out.split("Predicted IMDb rating: ")[1].split()[0])
    assert abs(rating - films["rating"].mean()) < 1.0

    assert main([*common, "--director", " nm1 "]) == 0  # ids work too
    assert main([*common]) == 0
    assert "none (debut or director not given)" in capsys.readouterr().out

    assert main([*common, "--genres", "Drma"]) == 1
    assert "Unknown genres ['Drma']" in capsys.readouterr().err


def test_cli_predict_without_model(tmp_path, capsys):
    args = ["--model-path", str(tmp_path / "missing.joblib"), "predict", "--year", "2025", "--genres", "Drama", "--runtime", "100"]
    assert main(args) == 1
    assert "Run `python -m movie_rating train` first" in capsys.readouterr().err
