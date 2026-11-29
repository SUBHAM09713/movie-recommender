"""Download and load MovieLens "latest-small" (GroupLens, University of Minnesota):
~100k ratings (0.5-5 stars) by ~600 users on ~9.7k movies."""

import io
import ssl
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _ssl_context():
    """Use certifi's CA bundle if available. Some Windows Python installs
    can't find the system certificates and fail with CERTIFICATE_VERIFY_FAILED."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _extract(zip_bytes: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith(".csv"):
                (DATA_DIR / Path(name).name).write_bytes(zf.read(name))


def download(force: bool = False) -> None:
    if not force and (DATA_DIR / "ratings.csv").exists():
        return
    DATA_DIR.mkdir(exist_ok=True)
    manual = DATA_DIR / "ml-latest-small.zip"
    if manual.exists():      # downloaded by hand in the browser
        print(f"Using {manual}")
        _extract(manual.read_bytes())
        return
    print(f"Downloading {URL} ...")
    try:
        with urlopen(URL, timeout=60, context=_ssl_context()) as r:
            _extract(r.read())
    except URLError as e:
        raise SystemExit(
            f"Download failed ({e.reason}).\n"
            f"Download it in your browser instead: {URL}\n"
            f"and save the zip as {manual}, then run this again."
        ) from e


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (ratings, movies). movies gets a 'year' column and a clean 'genres' string."""
    download()
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    tags_path = DATA_DIR / "tags.csv"
    if tags_path.exists():   # user tags like "mind-bending", "pixar": extra content info
        tags = pd.read_csv(tags_path).groupby("movieId")["tag"].apply(
            lambda t: " ".join(t.astype(str).str.lower()))
        movies["tags"] = movies["movieId"].map(tags).fillna("")
    else:
        movies["tags"] = ""
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$").astype("float")
    movies["genres"] = movies["genres"].replace("(no genres listed)", "")
    return ratings, movies


def temporal_split(ratings: pd.DataFrame, test_frac: float = 0.2, min_ratings: int = 10):
    """For every user, the LAST 20% of their ratings (by time) go to test.
    This mimics reality: we know a user's past and predict what they watch next.
    A random split would let the model peek at the future."""
    ratings = ratings.sort_values(["userId", "timestamp"])
    counts = ratings.groupby("userId")["movieId"].transform("size")
    ratings = ratings[counts >= min_ratings]
    rank = ratings.groupby("userId").cumcount()
    n = ratings.groupby("userId")["movieId"].transform("size")
    is_test = rank >= (n * (1 - test_frac)).round()
    return ratings[~is_test].copy(), ratings[is_test].copy()
