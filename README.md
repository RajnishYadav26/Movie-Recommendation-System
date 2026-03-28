# Movie Recommendation System

## Objective

Build a content-based movie recommendation system using **TF-IDF** or **Bag-of-Words (BoW)** on movie descriptions. The system recommends similar movies from textual similarity (no pre-trained embeddings).

## Dataset

**Source:** [IMDb Genres on Hugging Face](https://huggingface.co/datasets/jquigl/imdb-genres) (`jquigl/imdb-genres`).

**Columns used:**

| Field | Role |
|--------|------|
| `title` | Movie name |
| `description` | Plot summary (main feature for similarity) |
| `rating` | Optional context |
| `genres` / expanded genres | Optional context |

The app loads from the Hub unless `imdb-genres/train.csv` is a real CSV file on disk (not a Git LFS pointer).

## Approach

### 1. Data preprocessing

- Lowercase text
- Remove punctuation and special characters
- Remove stopwords (e.g. "the", "is", "and")
- Optional: stemming / lemmatization

This keeps descriptions comparable and reduces noise.

### 2. Text vectorization

- **TF-IDF (default in the app):** weights terms by how distinctive they are across all movies.
- **Bag-of-Words:** simpler frequency vectors; less nuanced than TF-IDF.

### 3. Similarity

**Cosine similarity** between TF-IDF vectors; higher score means more similar descriptions.

### 4. Recommendation flow

1. **Input:** movie title or free-text description.
2. **Process:** vectorize input, compare to all movie vectors, rank by similarity.
3. **Output:** top *N* similar movies (default 5; adjustable in the UI).

## Tech stack

- **Python** — Pandas, scikit-learn, NumPy
- **Streamlit** — `app.py`
- **Shared loader / helpers** — `recommender.py`
- Optional: NLTK for extra preprocessing

## Run the app

Use the module form so `streamlit` does not need to be on your `PATH`:

```bat
python -m streamlit run app.py
```

### Screenshots

![Streamlit movie recommender - main view](outputscreenshot/Screenshot%202026-03-28%20134004.png)

![Streamlit movie recommender - recommendations](outputscreenshot/Screenshot%202026-03-28%20134058.png)

Or run **`run_app.bat`** (cmd) or **`run_app.ps1`** (PowerShell) from this folder.

## Install dependencies

```bat
python -m pip install -r requirements.txt
```

## Hugging Face token (optional)

**PowerShell** (current session):

```powershell
$env:HF_TOKEN = "hf_your_token_here"
python -m streamlit run app.py
```

**Command Prompt** (current session):

```bat
set HF_TOKEN=hf_your_token_here
python -m streamlit run app.py
```

Do not commit real tokens. Revoke any exposed token at [Hugging Face → Access Tokens](https://huggingface.co/settings/tokens).

## Hugging Face CLI (if `hf` is not on PATH)

```bat
python -m huggingface_hub.cli.hf login
```

## Improvements

**Recommendation quality**

- Combine multiple features (title, genre, description)
- Use TF-IDF with n-grams
- Try denser representations (e.g. sentence embeddings)
- Explore hybrid content + collaborative filtering

**Scalability**

- Precompute similarity or use approximate nearest neighbors (ANN)
- Dimensionality reduction on sparse vectors
- Caching and vector databases for large catalogs

### Evaluation

- Cosine similarity scores
- Manual review of top-*K* lists
- Optional: precision@*K* if you add relevance labels

### Limitations

- Relies on text descriptions only (no user history in this version)
- Shallow semantics compared to large embedding models
- Can favor frequent vocabulary; cold-start on very novel wording

### Future work

- Word / contextual embeddings (e.g. Word2Vec, transformer encoders)
- User ratings and collaborative signals
- Richer NLP preprocessing
- Deployment (e.g. hosted Streamlit or API)

## Conclusion

The project shows how **TF-IDF** and **cosine similarity** can power a simple, effective content-based recommender using only text.
