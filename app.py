import os
import ast
import numpy as np
import pandas as pd
import streamlit as st
import requests

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# ---------- CONFIG ----------
load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
DEFAULT_POSTER = (
    "https://dummyimage.com/300x450/"
    "222222/ffffff&text=Poster+Unavailable"
)
# ---------- DATA LOADING ----------
@st.cache_data
def load_data():
    files = os.listdir(".")

    if (
        "tmdb_5000_movies.csv" in files
        and "tmdb_5000_credits.csv" in files
    ):
        movies = pd.read_csv("tmdb_5000_movies.csv")
        credits = pd.read_csv("tmdb_5000_credits.csv")
        return movies, credits, True

    demo_movies = pd.DataFrame({
        "title": ["Avatar", "Titanic", "Star Wars", "Avengers", "Inception"],
        "genres": [["Action Adventure SciFi"],
                   ["Romance Drama"],
                   ["SciFi Action"],
                   ["Action Adventure"],
                   ["Thriller SciFi"]],
        "overview": [["futuristic world"],
                     ["ocean disaster"],
                     ["space opera"],
                     ["superheroes"],
                     ["dream heist"]]
    })

    return demo_movies, pd.DataFrame(), False


# ---------- HELPERS ----------
def safe_convert(text, func):
    try:
        return func(ast.literal_eval(text))
    except Exception:
        return []


def convert(text):
    return safe_convert(text, lambda x: [i["name"] for i in x])


def convert3(text):
    L = []
    count = 0

    for i in safe_convert(text, lambda x: x):
        if count < 3:
            L.append(i["name"])
            count += 1
        else:
            break

    return L


def fetch_director(text):
    for i in safe_convert(text, lambda x: x):
        if i.get("job") == "Director":
            return [i["name"]]
    return []


def collapse(L):
    return [i.replace(" ", "") for i in L if isinstance(i, str)]


# ---------- PROCESS ----------
@st.cache_data
def process_data(movies, credits, have_full_data):

    if movies.empty:
        return pd.DataFrame()

    if have_full_data and not credits.empty:
        movies = movies.merge(
            credits,
            on="title",
            how="inner"
        )

    cols = [
        "movie_id",
        "title",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew",
    ]

    movies = movies[
        [c for c in cols if c in movies.columns]
    ]

    movies = movies.dropna(subset=["overview"]).head(2000)

    if "genres" in movies.columns:
        movies["genres"] = movies["genres"].apply(convert)
        movies["genres"] = movies["genres"].apply(collapse)

    if "keywords" in movies.columns:
        movies["keywords"] = movies["keywords"].apply(convert)

    if "cast" in movies.columns:
        movies["cast"] = movies["cast"].apply(convert3)

    if "crew" in movies.columns:
        movies["crew"] = movies["crew"].apply(fetch_director)

    movies["overview"] = movies["overview"].apply(
        lambda x: x.split()[:20]
    )

    tag_cols = ["overview"]

    for c in ["genres", "keywords", "cast", "crew"]:
        if c in movies.columns:
            tag_cols.append(c)

    movies["tags"] = movies[tag_cols].apply(
        lambda row: sum(row, []),
        axis=1,
    )

    movies["tags"] = movies["tags"].apply(
        lambda x: " ".join(x).lower()
    )

    return movies


# ---------- MODEL ----------
@st.cache_data
def build_model(movies):

    if movies.empty:
        return None, movies

    tfidf = TfidfVectorizer(
        max_features=3000,
        stop_words="english"
    )

    vector = tfidf.fit_transform(
        movies["tags"]
    ).toarray()

    svd = TruncatedSVD(
        n_components=30,
        random_state=42
    )

    reduced = svd.fit_transform(vector)

    similarity = cosine_similarity(reduced)

    return similarity, movies


# ---------- RECOMMEND ----------
def recommend(movie, similarity, movies):

    try:
        idx = np.where(
            movies["title"]
            .str.contains(movie, case=False)
        )[0][0]

        distances = sorted(
            list(enumerate(similarity[idx])),
            reverse=True,
            key=lambda x: x[1]
        )

        return [i[0] for i in distances[1:6]]

    except Exception:
        return []


# ---------- POSTER ----------
def fetch_poster_by_title(title):

    if not TMDB_API_KEY:
        return DEFAULT_POSTER

    try:

        clean_title = (
            title.replace("³", "3")
                 .replace("²", "2")
                 .strip()
        )

        url = "https://api.themoviedb.org/3/search/movie"

        response = requests.get(
            url,
            params={
                "api_key": TMDB_API_KEY,
                "query": clean_title,
                "include_adult": False
            },
            timeout=10
        )

        if response.status_code != 200:
            return DEFAULT_POSTER

        data = response.json()

        results = data.get("results", [])

        if len(results) > 0:

            for movie in results:

                poster_path = movie.get("poster_path")

                if poster_path:
                    return (
                        f"https://image.tmdb.org/t/p/w500"
                        f"{poster_path}"
                    )

        return DEFAULT_POSTER

    except Exception:
        return DEFAULT_POSTER
# ---------- UI ----------
st.set_page_config(
    page_title="Movie Recommender",
    layout="wide"
)

st.title("🎬 Movie Recommender")

st.markdown(
    "**TF-IDF + SVD | Uses local TMDB CSV files if present**"
)

movies_raw, credits_raw, have_full_data = load_data()

movies_df = process_data(
    movies_raw,
    credits_raw,
    have_full_data
)

similarity, movies_df = build_model(movies_df)



if "movie_id" in movies_df.columns:
    st.write("Sample Movie IDs")
    st.dataframe(movies_df[["title", "movie_id"]].head())
else:
    st.error("movie_id column not found!")

st.sidebar.header("Stats")

st.sidebar.metric(
    "Movies",
    len(movies_df)
)

st.sidebar.metric(
    "Vector Dimension",
    30
)

selected_movie = st.selectbox(
    "🎥 Select Movie",
    movies_df["title"].tolist()
)

if st.button("🔍 Recommend!"):

    recommendations = recommend(
        selected_movie,
        similarity,
        movies_df
    )

    if recommendations:

        st.success(
            f"Top picks for '{selected_movie}'"
        )

        cols = st.columns(5)

        for col, idx in zip(cols, recommendations):

            movie = movies_df.iloc[idx]

            title = movie["title"]

            with col:

               st.write(title)

               poster = fetch_poster_by_title(title)

               st.image(
                  poster,
                  use_container_width=True
    )

    else:

        st.warning(
            "No recommendations found."
        )