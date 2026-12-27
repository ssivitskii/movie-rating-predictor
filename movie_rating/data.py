"""Download the official IMDb datasets and build the table of rated feature films."""

from __future__ import annotations

import csv
import shutil
import ssl
import sys
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

BASE_URL = "https://datasets.imdbws.com"
RAW_FILES = ("title.basics", "title.ratings", "title.crew", "name.basics")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MOVIES_FILE = "movies.csv"
DIRECTORS_FILE = "directors.csv"
# An average of fewer votes is too noisy to be a useful target.
MIN_VOTES = 1000

_CHUNK = 500_000
# IMDb TSV files mark missing values with \N and contain unbalanced quotes in titles.
_TSV = dict(sep="\t", na_values=["\\N"], keep_default_na=False, quoting=csv.QUOTE_NONE, dtype=str)


def download(raw_dir: Path) -> None:
    """Download the raw files that are not in `raw_dir` yet."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Offer only the classic X25519 key exchange. Some networks stall TLS connections that offer the
    # post-quantum X25519MLKEM768, which OpenSSL 3.5 enables by default: the download hangs.
    context = ssl.create_default_context()
    context.set_ecdh_curve("X25519")
    for name in RAW_FILES:
        target = raw_dir / f"{name}.tsv.gz"
        if target.exists():
            continue
        print(f"Downloading {BASE_URL}/{name}.tsv.gz ...", file=sys.stderr, flush=True)
        partial = raw_dir / f"{name}.tsv.gz.part"
        with urllib.request.urlopen(f"{BASE_URL}/{name}.tsv.gz", timeout=60, context=context) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        partial.rename(target)


def _read(path: Path, columns: list[str], keep: Callable[[pd.DataFrame], pd.Series]) -> pd.DataFrame:
    """Read a large TSV in chunks, keeping only the rows selected by `keep`."""
    chunks = [chunk[keep(chunk)] for chunk in pd.read_csv(path, usecols=columns, chunksize=_CHUNK, **_TSV)]
    return pd.concat(chunks, ignore_index=True)


def build_dataset(raw_dir: Path, last_year: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (movies, directors) built from the raw IMDb files.

    movies: non-adult feature films released up to `last_year` (default: last calendar year) with at
    least MIN_VOTES votes. The current year is left out: its films that already reached MIN_VOTES are
    an early, hyped subset with inflated ratings.
    directors: names of the people who directed those films.
    """
    last_year = date.today().year - 1 if last_year is None else last_year
    ratings = pd.read_csv(raw_dir / "title.ratings.tsv.gz", **_TSV).astype({"averageRating": float, "numVotes": int})
    ratings = ratings[ratings["numVotes"] >= MIN_VOTES]
    rated = set(ratings["tconst"])

    basics = _read(
        raw_dir / "title.basics.tsv.gz",
        ["tconst", "titleType", "primaryTitle", "isAdult", "startYear", "runtimeMinutes", "genres"],
        lambda c: (c["titleType"] == "movie") & (c["isAdult"] == "0") & c["startYear"].notna() & c["tconst"].isin(rated),
    )
    crew = _read(raw_dir / "title.crew.tsv.gz", ["tconst", "directors"], lambda c: c["tconst"].isin(rated))

    merged = basics.merge(ratings, on="tconst").merge(crew, on="tconst", how="left")
    movies = pd.DataFrame(
        {
            "tconst": merged["tconst"],
            "title": merged["primaryTitle"],
            "year": merged["startYear"].astype(int),
            "runtime": pd.to_numeric(merged["runtimeMinutes"]).astype(float),
            "genres": merged["genres"],
            "directors": merged["directors"],
            "rating": merged["averageRating"],
            "votes": merged["numVotes"],
        }
    )
    movies = movies[movies["year"] <= last_year].sort_values(["year", "tconst"], ignore_index=True)

    director_ids = set(movies["directors"].dropna().str.split(",").explode())
    directors = _read(raw_dir / "name.basics.tsv.gz", ["nconst", "primaryName"], lambda c: c["nconst"].isin(director_ids))
    directors = directors.rename(columns={"nconst": "director", "primaryName": "name"}).sort_values("director", ignore_index=True)
    return movies, directors


def prepare(data_dir: Path = DATA_DIR) -> None:
    """Download the raw files if needed and write the processed tables to `data_dir`."""
    download(data_dir / "raw")
    movies, directors = build_dataset(data_dir / "raw")
    movies.to_csv(data_dir / MOVIES_FILE, index=False)
    directors.to_csv(data_dir / DIRECTORS_FILE, index=False)
    print(f"Saved {len(movies)} movies and {len(directors)} directors to {data_dir}", file=sys.stderr)


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the processed tables, preparing them first if they are missing."""
    if not (data_dir / MOVIES_FILE).exists() or not (data_dir / DIRECTORS_FILE).exists():
        prepare(data_dir)
    movies = pd.read_csv(
        data_dir / MOVIES_FILE,
        dtype={"tconst": str, "title": str, "year": int, "runtime": float, "genres": str, "directors": str, "rating": float, "votes": int},
    )
    directors = pd.read_csv(data_dir / DIRECTORS_FILE, dtype=str, keep_default_na=False)
    return movies, directors
