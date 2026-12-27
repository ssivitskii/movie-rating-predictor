"""Command-line interface: `python -m movie_rating {prepare,train,predict}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import data
from . import model as m


def cmd_prepare(args: argparse.Namespace) -> int:
    data.prepare(args.data_dir)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    movies, directors = data.load_dataset(args.data_dir)
    result = m.train(movies, directors)
    m.save(result, args.model_path)

    print(f"Films: {result.n_train} released before {m.SPLIT_YEAR} (train), {result.n_test} from {m.SPLIT_YEAR} (test)\n")
    print(f"{'Test period':<28}{'MAE':>7}{'RMSE':>7}{'R2':>7}")
    for name, scores in (("Baseline: train mean", result.baseline), ("Gradient boosting", result.test)):
        print(f"{name:<28}{scores['MAE']:>7.3f}{scores['RMSE']:>7.3f}{scores['R2']:>7.3f}")
    print("\nModel MAE by director history:")
    for name, (count, mae) in result.test_by_history.items():
        print(f"  {name}: {mae:.3f} ({count} films)")
    print(f"\nModel refitted on all {result.n_train + result.n_test} films and saved to {args.model_path}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    genres = [g.strip() for g in args.genres.split(",") if g.strip()]
    try:
        bundle = m.load(args.model_path)
        rating, features = m.predict_rating(
            bundle, year=args.year, genres=genres, runtime=args.runtime, directors=args.director
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Predicted IMDb rating: {rating:.1f}")
    films = int(features["director_films"])
    if films:
        print(f"Director history: {films} earlier films, mean rating {features['director_mean']:.1f}")
    else:
        print("Director history: none (debut or director not given)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movie_rating", description="Predict a film's IMDb rating from its metadata")
    parser.add_argument("--data-dir", type=Path, default=data.DATA_DIR, help="where the IMDb data is stored")
    parser.add_argument("--model-path", type=Path, default=m.DEFAULT_MODEL_PATH, help="where the model is stored")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="download the IMDb files and build the movie table").set_defaults(func=cmd_prepare)
    sub.add_parser("train", help="train the model and print test-period metrics").set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="predict the rating of one film")
    p.add_argument("--year", type=int, required=True, help="release year")
    p.add_argument("--genres", required=True, help="comma-separated IMDb genres, e.g. Drama,Crime")
    p.add_argument("--runtime", type=float, required=True, help="running time, minutes")
    p.add_argument(
        "--director", action="append", default=[], help="director name or IMDb id (nm...); repeat for co-directors"
    )
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
