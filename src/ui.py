from __future__ import annotations

import html
import io

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.classes import ANIME_CLASSES, NUM_CLASSES, get_display_name
from src.inference import (
    ModelLoadError,
    PredictionError,
    PredictionResult,
    load_model,
    predict_top_k,
)
from src.jikan import AnimeDetails, JikanAPIError, fetch_anime_details

_CUSTOM_CSS = """
<style>
.av-hero {
    padding: 1.1rem 1.4rem;
    border-radius: 0.9rem;
    background: linear-gradient(135deg, rgba(255, 75, 75, 0.12), rgba(99, 102, 241, 0.12));
    border: 1px solid rgba(128, 128, 128, 0.22);
    margin-bottom: 1.25rem;
}
.av-hero h1 {
    margin: 0 0 0.3rem 0;
    font-size: 2rem;
}
.av-hero p {
    margin: 0;
    opacity: 0.88;
}
.av-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.45rem 0 0.75rem 0;
}
.av-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 500;
    background: rgba(99, 102, 241, 0.14);
    border: 1px solid rgba(99, 102, 241, 0.35);
}
.av-badge-conf-high {
    background: rgba(16, 185, 129, 0.15);
    border-color: rgba(16, 185, 129, 0.4);
}
.av-badge-conf-mid {
    background: rgba(245, 158, 11, 0.15);
    border-color: rgba(245, 158, 11, 0.4);
}
.av-badge-conf-low {
    background: rgba(239, 68, 68, 0.15);
    border-color: rgba(239, 68, 68, 0.4);
}
</style>
"""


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


def _confidence_badge_html(confidence: float) -> str:
    pct = confidence * 100
    if confidence >= 0.7:
        cls, label = "av-badge-conf-high", f"High confidence ({pct:.1f}%)"
    elif confidence >= 0.4:
        cls, label = "av-badge-conf-mid", f"Moderate confidence ({pct:.1f}%)"
    else:
        cls, label = "av-badge-conf-low", f"Low confidence ({pct:.1f}%)"
    return f'<span class="av-badge {cls}">{html.escape(label)}</span>'


def _render_genre_badges(genres: tuple[str, ...]) -> None:
    if not genres:
        return
    pills = "".join(f'<span class="av-badge">{html.escape(genre)}</span>' for genre in genres)
    st.markdown(f'<div class="av-badges">{pills}</div>', unsafe_allow_html=True)


def _render_sidebar() -> tuple[int, float]:
    with st.sidebar:
        st.header("Settings")
        top_k = st.slider("Top-K predictions", min_value=1, max_value=5, value=3)
        min_confidence = st.slider(
            "Confidence warning threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.40,
            step=0.05,
            format="%.0f%%",
            help="Show a low-confidence notice when the top match is below this threshold.",
        )

        st.divider()
        st.subheader("Model Info")
        st.caption(f"Backbone: ResNet-50 ({NUM_CLASSES} anime classes)")

        with st.expander(f"Supported titles ({NUM_CLASSES})"):
            search_term = st.text_input("Filter titles", placeholder="Type an anime name...")
            clean_titles = sorted({get_display_name(name) for name in ANIME_CLASSES})
            if search_term.strip():
                needle = search_term.strip().lower()
                filtered = [title for title in clean_titles if needle in title.lower()]
            else:
                filtered = clean_titles

            st.caption(f"Showing {len(filtered)} of {len(clean_titles)} unique titles")
            for title in filtered[:50]:
                st.write(f"• {title}")
            if len(filtered) > 50:
                st.caption("Narrow your filter to view more titles.")

    return top_k, min_confidence


def _render_empty_state() -> None:
    cols = st.columns(3, gap="medium")
    cards = [
        ("1. Upload Image", "Drop a JPG, PNG, or WEBP screenshot or character image above."),
        ("2. ResNet-50 Match", f"Classifies across {NUM_CLASSES} anime titles with top-K confidence scores."),
        ("3. Live MAL Details", "Fetches synopsis, score, studios, genres, and trailer from Jikan v4."),
    ]
    for col, (heading, body) in zip(cols, cards, strict=True):
        with col:
            with st.container(border=True):
                st.subheader(heading)
                st.write(body)


def _render_predictions(
    predictions: list[PredictionResult],
    *,
    min_confidence: float,
) -> PredictionResult:
    """Display top-K predictions inside a bordered card and return the selected one."""
    top_pred = predictions[0]
    with st.container(border=True):
        st.subheader("Prediction Results")
        st.markdown(f"### {top_pred.label}")
        st.markdown(_confidence_badge_html(top_pred.confidence), unsafe_allow_html=True)

        if top_pred.confidence < min_confidence:
            st.warning(
                "Confidence is below your threshold. Try cropping closer to the character or inspect "
                "other top candidates below."
            )

        if len(predictions) == 1:
            st.progress(min(max(top_pred.confidence, 0.0), 1.0))
            return top_pred

        st.divider()
        selected_idx = st.radio(
            "Select a candidate to inspect details",
            options=list(range(len(predictions))),
            format_func=lambda idx: (
                f"#{idx + 1}  {predictions[idx].label} — {predictions[idx].confidence * 100:.1f}%"
            ),
        )

        with st.expander("Score breakdown", expanded=False):
            for rank, pred in enumerate(predictions, start=1):
                st.write(f"{rank}. **{pred.label}** ({pred.confidence * 100:.1f}%)")
                st.progress(min(max(pred.confidence, 0.0), 1.0))

    return predictions[selected_idx]


def _render_anime_details(details: AnimeDetails) -> None:
    """Render structured anime details in tabs."""
    with st.container(border=True):
        st.subheader(details.title)

        alt_titles: list[str] = []
        if details.english_title and details.english_title != details.title:
            alt_titles.append(f"**English:** {details.english_title}")
        if details.japanese_title:
            alt_titles.append(f"**Japanese:** {details.japanese_title}")
        if alt_titles:
            st.caption(" · ".join(alt_titles))

        overview_tab, trailer_tab = st.tabs(["Overview", "Trailer"])

        with overview_tab:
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

                _render_genre_badges(details.genres)

                if details.status:
                    st.write(f"**Status:** {details.status}")
                if details.studios:
                    st.write(f"**Studios:** {', '.join(details.studios)}")
                if details.mal_url:
                    st.link_button("View on MyAnimeList", details.mal_url, use_container_width=True)

            if details.synopsis:
                st.divider()
                st.markdown("**Synopsis**")
                st.write(details.synopsis)

        with trailer_tab:
            if details.trailer_url:
                try:
                    st.video(details.trailer_url)
                except Exception:
                    if details.trailer_thumbnail_url:
                        st.image(details.trailer_thumbnail_url, use_container_width=True)
                st.link_button("Open Trailer in Browser", details.trailer_url)
            elif details.trailer_thumbnail_url:
                st.image(details.trailer_thumbnail_url, use_container_width=True)
            else:
                st.info("No trailer is available for this title on Jikan.")


def main() -> None:
    """Run the Streamlit AnimeVision app."""
    st.set_page_config(page_title="AnimeVision", page_icon="🎬", layout="wide")
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="av-hero">
            <h1>🎬 AnimeVision</h1>
            <p>Identify anime from screenshots or character art and explore series metadata via Jikan / MyAnimeList.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_k, min_confidence = _render_sidebar()

    uploaded_file = st.file_uploader(
        "Upload an anime image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP",
    )
    if uploaded_file is None:
        _render_empty_state()
        return

    image_bytes = uploaded_file.getvalue()
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            display_image = opened.convert("RGB")
    except (OSError, UnidentifiedImageError):
        st.error("The uploaded file could not be opened as a valid image.")
        return

    left_col, right_col = st.columns([1, 1.45], gap="large")

    with left_col:
        with st.container(border=True):
            st.image(
                display_image,
                caption=f"{uploaded_file.name} ({display_image.width}×{display_image.height})",
                use_container_width=True,
            )

        try:
            with st.spinner("Running anime classification..."):
                predictions = get_cached_predictions(image_bytes, top_k=top_k)
        except ModelLoadError as exc:
            st.error(str(exc))
            return
        except PredictionError as exc:
            st.error(str(exc))
            return

        selected_prediction = _render_predictions(predictions, min_confidence=min_confidence)

    with right_col:
        custom_query = st.text_input(
            "Jikan search query (optional override)",
            value=selected_prediction.label,
            key=f"query_{selected_prediction.class_index}",
        )
        lookup_name = custom_query.strip() or selected_prediction.label

        try:
            with st.spinner(f"Fetching details for {lookup_name}..."):
                details = get_cached_anime_details(lookup_name)
        except JikanAPIError as exc:
            st.error(str(exc))
            return

        if details is None:
            st.warning(f"No anime details found on Jikan for '{lookup_name}'.")
        else:
            _render_anime_details(details)


if __name__ == "__main__":
    main()
