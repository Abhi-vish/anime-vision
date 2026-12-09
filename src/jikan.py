from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

JIKAN_ANIME_URL = "https://api.jikan.moe/v4/anime"
DEFAULT_TIMEOUT_SECONDS = 10.0


class JikanAPIError(RuntimeError):
    """Raised when the Jikan API request fails or returns an invalid payload."""


@dataclass(frozen=True)
class AnimeDetails:
    """Structured anime metadata parsed from Jikan v4."""

    title: str
    english_title: str | None
    japanese_title: str | None
    image_url: str | None
    genres: tuple[str, ...]
    synopsis: str | None
    score: float | None
    episodes: int | None
    status: str | None
    year: int | None
    studios: tuple[str, ...]
    mal_url: str | None
    trailer_url: str | None
    trailer_thumbnail_url: str | None


def _parse_anime_entry(entry: dict[str, Any]) -> AnimeDetails:
    images = entry.get("images") or {}
    jpg = images.get("jpg") or {}
    image_url = jpg.get("large_image_url") or jpg.get("image_url")

    trailer = entry.get("trailer") or {}
    trailer_images = trailer.get("images") or {}
    trailer_thumbnail = (
        trailer_images.get("maximum_image_url")
        or trailer_images.get("large_image_url")
        or trailer_images.get("image_url")
    )
    trailer_url = trailer.get("url") or trailer.get("embed_url")

    genres = tuple(
        item["name"] for item in (entry.get("genres") or []) if isinstance(item, dict) and item.get("name")
    )
    studios = tuple(
        item["name"] for item in (entry.get("studios") or []) if isinstance(item, dict) and item.get("name")
    )

    return AnimeDetails(
        title=entry.get("title") or "Unknown Title",
        english_title=entry.get("title_english"),
        japanese_title=entry.get("title_japanese"),
        image_url=image_url,
        genres=genres,
        synopsis=entry.get("synopsis"),
        score=entry.get("score"),
        episodes=entry.get("episodes"),
        status=entry.get("status"),
        year=entry.get("year"),
        studios=studios,
        mal_url=entry.get("url"),
        trailer_url=trailer_url,
        trailer_thumbnail_url=trailer_thumbnail,
    )


def fetch_anime_details(
    anime_name: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
) -> AnimeDetails | None:
    """Fetch top-matching anime metadata from Jikan v4.

    Returns ``None`` when Jikan returns no matching anime entries.
    Raises ``JikanAPIError`` on transport failures, rate limits, or HTTP/JSON errors.
    """
    query = anime_name.strip()
    if not query:
        return None

    client = session or requests
    params = {"q": query, "sfw": "true", "limit": 1}

    try:
        response = client.get(JIKAN_ANIME_URL, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise JikanAPIError(f"Failed to reach Jikan API: {exc}") from exc

    if response.status_code == 429:
        raise JikanAPIError("Jikan API rate limit reached. Please try again in a few seconds.")

    if response.status_code != 200:
        detail = response.reason or "Unknown error"
        try:
            error_payload = response.json()
            if isinstance(error_payload, dict) and error_payload.get("message"):
                detail = str(error_payload["message"])
        except ValueError:
            pass
        raise JikanAPIError(f"Jikan API returned HTTP {response.status_code}: {detail}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise JikanAPIError(f"Jikan API returned invalid JSON: {exc}") from exc

    entries = payload.get("data") if isinstance(payload, dict) else None
    if not entries:
        return None

    first_entry = entries[0]
    if not isinstance(first_entry, dict):
        raise JikanAPIError("Jikan API returned an unexpected entry format.")

    return _parse_anime_entry(first_entry)
