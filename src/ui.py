from __future__ import annotations

import io

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.inference import (
    ModelLoadError,
    PredictionError,
    PredictionResult,
    load_model,
    predict_top_k,
)
from src.jikan import AnimeDetails, JikanAPIError, fetch_anime_details


@st.cache_resource(show_spinner="Loading AnimeVision ResNet-50 model...")
def get_cached_model():
    """Load and cache the PyTorch model across Streamlit reruns."""
    return load_model()


@st.cache_data(show_spinner=False)
def get_cached_predictions(image_bytes: bytes, top_k: int) -> list[PredictionResult]:
    """Run and cache top-K predictions keyed by uploaded image bytes."""
    model, device = get_cached_model()
    with Image.open(io.BytesIO(image_bytes)) as img:
        return predict_top_k(img, model=model, device=device, top_k=top_k)


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_anime_details(anime_name: str) -> AnimeDetails | None:
    """Cache Jikan API lookups for one hour to reduce rate-limit pressure."""
    return fetch_anime_details(anime_name)


def _render_predictions(predictions: list[PredictionResult]) -> PredictionResult:
    """Display top-K predictions and return the user-selected prediction."""
    top_pred = predictions[0]
    st.subheader("Top Prediction")
    st.metric(label=top_pred.label, value=f"{top_pred.confidence * 100:.1f}% confidence")

    if len(predictions) == 1:
        return top_pred

    st.caption("Top candidates (select one to view its details):")
    for rank, pred in enumerate(predictions, start=1):
        st.write(f"{rank}. **{pred.label}** — {pred.confidence * 100:.1f}%")
        st.progress(min(max(pred.confidence, 0.0), 1.0))

    options = list(range(len(predictions)))
    selected_idx = st.selectbox(
        "Inspect anime details for",
        options=options,
        format_func=lambda idx: f"{predictions[idx].label} ({predictions[idx].confidence * 100:.1f}%)",
    )
    return predictions[selected_idx]


def _render_anime_details(details: AnimeDetails) -> None:
    """Render structured anime details in the right column."""
    st.subheader(details.title)

    alt_titles: list[str] = []
    if details.english_title and details.english_title != details.title:
        alt_titles.append(f"**English:** {details.english_title}")
    if details.japanese_title:
        alt_titles.append(f"**Japanese:** {details.japanese_title}")
    if alt_titles:
        st.write(" · ".join(alt_titles))

    poster_col, meta_col = st.columns([1, 1.5], gap="medium")
    with poster_col:
        if details.image_url:
            st.image(details.image_url, use_container_width=True)

    with meta_col:
        metric_items = [
            ("MAL Score", f"{details.score:.2f}" if details.score is not None else "N/A"),
            ("Episodes", str(details.episodes) if details.episodes is not None else "N/A"),
            ("Year", str(details.year) if details.year is not None else "N/A"),
        ]
        m_cols = st.columns(len(metric_items))
        for col, (label, value) in zip(m_cols, metric_items, strict=True):
            col.metric(label, value)

        if details.status:
            st.write(f"**Status:** {details.status}")
        if details.genres:
            st.write(f"**Genres:** {', '.join(details.genres)}")
        if details.studios:
            st.write(f"**Studios:** {', '.join(details.studios)}")
        if details.mal_url:
            st.link_button("View on MyAnimeList", details.mal_url)

    if details.synopsis:
        st.divider()
        st.subheader("Synopsis")
        st.write(details.synopsis)

    if details.trailer_url or details.trailer_thumbnail_url:
        st.divider()
        st.subheader("Trailer")
        if details.trailer_url:
            try:
                st.video(details.trailer_url)
            except Exception:
                if details.trailer_thumbnail_url:
                    st.image(details.trailer_thumbnail_url, use_container_width=True)
                st.markdown(f"[Watch trailer]({details.trailer_url})")
        elif details.trailer_thumbnail_url:
            st.image(details.trailer_thumbnail_url, use_container_width=True)


def main() -> None:
    """Run the Streamlit AnimeVision app."""
    st.set_page_config(page_title="AnimeVision", page_icon="🎬", layout="wide")
    st.title("AnimeVision")
    st.caption("Upload an anime screenshot or character image to identify the series and fetch its details.")

    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-K predictions", min_value=1, max_value=5, value=3)

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_file is None:
        return

    image_bytes = uploaded_file.getvalue()
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            display_image = opened.convert("RGB")
    except (OSError, UnidentifiedImageError):
        st.error("The uploaded file could not be opened as a valid image.")
        return

    left_col, right_col = st.columns([1, 1.4], gap="large")

    with left_col:
        st.image(display_image, caption="Uploaded Image", use_container_width=True)
        try:
            with st.spinner("Running anime classification..."):
                predictions = get_cached_predictions(image_bytes, top_k=top_k)
        except ModelLoadError as exc:
            st.error(str(exc))
            return
        except PredictionError as exc:
            st.error(str(exc))
            return

        selected_prediction = _render_predictions(predictions)

    with right_col:
        try:
            with st.spinner(f"Fetching details for {selected_prediction.label}..."):
                details = get_cached_anime_details(selected_prediction.label)
        except JikanAPIError as exc:
            st.error(str(exc))
            return

        if details is None:
            st.warning(f"No anime details found on Jikan for '{selected_prediction.label}'.")
        else:
            _render_anime_details(details)


if __name__ == "__main__":
    main()
