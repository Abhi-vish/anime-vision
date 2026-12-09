# AnimeVision

Welcome to **AnimeVision**, a deep learning-powered tool that recognizes anime from images using a fine-tuned ResNet-50 classifier (231 classes) and fetches detailed series metadata via the Jikan v4 REST API.

## Features

- **Image Recognition:** Fine-tuned ResNet-50 model with top-K predictions and confidence scores.
- **Anime Metadata:** Fetches title, English/Japanese titles, score, episodes, status, genres, studios, synopsis, MAL link, and trailer from the Jikan v4 API.
- **Interactive UI:** Streamlit interface with cached model loading, cached API lookups, and candidate selection.
- **Modular Structure:** Organized under `src/` with decoupled inference, API client, label normalization, and UI modules.

## Project Structure

```text
Animevision/
├── app.py                  # Streamlit entrypoint (`streamlit run app.py`)
├── pyproject.toml          # Project metadata and dependencies
├── models/
│   └── 20epoch-model.pth   # Git LFS model checkpoint
├── src/
│   ├── __init__.py
│   ├── classes.py          # 231 class labels + display/search normalization
│   ├── inference.py        # Model loading, RGB preprocessing, top-K inference
│   ├── jikan.py            # Jikan v4 API client and response parsing
│   └── ui.py               # Streamlit interface and caching
└── tests/                  # Unit tests
```

## Demo Video

![Untitled video - Made with Clipchamp (4)](https://github.com/Abhi-vish/Animevision/assets/109618783/bca69021-4664-4e3d-9ea1-cfa382fcde03)

## Getting Started

### Prerequisites

- Python 3.11+
- [Git LFS](https://git-lfs.com/) (required to download `models/20epoch-model.pth`)

### Installation

1. Clone the repository and pull the Git LFS model checkpoint:
   ```sh
   git clone https://github.com/Abhi-vish/Animevision.git
   cd Animevision
   git lfs pull
   ```

2. Install dependencies with `uv`:
   ```sh
   uv sync
   ```

### Running the App

```sh
# With uv
uv run streamlit run app.py

# Or directly
streamlit run app.py
```
