from __future__ import annotations

import unittest
from unittest.mock import Mock

import requests

from src.jikan import JikanAPIError, fetch_anime_details


def _make_response(status_code: int, json_data=None, *, reason: str = "OK", json_error: bool = False):
    response = Mock(spec=requests.Response)
    response.status_code = status_code
    response.reason = reason
    if json_error:
        response.json.side_effect = ValueError("Invalid JSON")
    else:
        response.json.return_value = json_data
    return response


class TestJikanClient(unittest.TestCase):
    def test_empty_query_returns_none_without_request(self) -> None:
        session = Mock(spec=requests.Session)
        self.assertIsNone(fetch_anime_details("   ", session=session))
        session.get.assert_not_called()

    def test_successful_parse(self) -> None:
        payload = {
            "data": [
                {
                    "title": "Cowboy Bebop",
                    "title_english": "Cowboy Bebop",
                    "title_japanese": "カウボーイビバップ",
                    "images": {"jpg": {"large_image_url": "https://example.com/poster.jpg"}},
                    "genres": [{"name": "Action"}, {"name": "Sci-Fi"}],
                    "studios": [{"name": "Sunrise"}],
                    "synopsis": "Space bounty hunters.",
                    "score": 8.75,
                    "episodes": 26,
                    "status": "Finished Airing",
                    "year": 1998,
                    "url": "https://myanimelist.net/anime/1",
                    "trailer": {
                        "url": "https://www.youtube.com/watch?v=123",
                        "images": {"maximum_image_url": "https://example.com/thumb.jpg"},
                    },
                }
            ]
        }
        session = Mock(spec=requests.Session)
        session.get.return_value = _make_response(200, payload)

        details = fetch_anime_details("Cowboy Bebop", session=session)
        self.assertIsNotNone(details)
        assert details is not None
        self.assertEqual(details.title, "Cowboy Bebop")
        self.assertEqual(details.genres, ("Action", "Sci-Fi"))
        self.assertEqual(details.studios, ("Sunrise",))
        self.assertEqual(details.score, 8.75)
        self.assertEqual(details.episodes, 26)
        self.assertEqual(details.trailer_url, "https://www.youtube.com/watch?v=123")

        session.get.assert_called_once()
        _, kwargs = session.get.call_args
        self.assertEqual(kwargs["params"], {"q": "Cowboy Bebop", "sfw": "true", "limit": 1})
        self.assertEqual(kwargs["timeout"], 10.0)

    def test_empty_data_returns_none(self) -> None:
        session = Mock(spec=requests.Session)
        session.get.return_value = _make_response(200, {"data": []})
        self.assertIsNone(fetch_anime_details("Nonexistent", session=session))

    def test_rate_limit_raises_jikan_error(self) -> None:
        session = Mock(spec=requests.Session)
        session.get.return_value = _make_response(429, {"message": "Too Many Requests"}, reason="Too Many Requests")
        with self.assertRaises(JikanAPIError):
            fetch_anime_details("Naruto", session=session)

    def test_non_json_error_response_is_handled(self) -> None:
        session = Mock(spec=requests.Session)
        session.get.return_value = _make_response(502, reason="Bad Gateway", json_error=True)
        with self.assertRaises(JikanAPIError) as ctx:
            fetch_anime_details("Naruto", session=session)
        self.assertIn("502", str(ctx.exception))

    def test_network_exception_raises_jikan_error(self) -> None:
        session = Mock(spec=requests.Session)
        session.get.side_effect = requests.Timeout("timed out")
        with self.assertRaises(JikanAPIError):
            fetch_anime_details("Naruto", session=session)


if __name__ == "__main__":
    unittest.main()
