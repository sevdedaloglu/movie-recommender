# Recommender System and ML API

**Student:** Sevde Daloğlu  
**Group:** 11-413a  
**Course:** 413  
**Service:** movie recommendations  
**Dataset:** MovieLens ml-latest-small (GroupLens), 610 users, 9,742 movies, 100,836 ratings  
**Repository:** https://github.com/sevdedaloglu/movie-recommender

## 1. What was built

The project recommends movies and serves those recommendations from a small HTTP API.

The shelf has three layers:

1. Two classic model families: content-based filtering, and collaborative filtering (both item-item and user-user).
2. Product rules that do not need a trained model: Bayesian popularity, also-liked, same primary genre, and recently rated.
3. A modern retrieval model: a two-tower network. A hybrid list mixes that model with item similarity and content, then spreads genres apart so the list is not ten versions of the same film.

The API is FastAPI. Tests are pytest. `.github/workflows/pytest.yml` runs them on every push and pull request.

Classic models are fit in memory when the API starts. The two-tower model is trained offline and loaded from `artifacts/two_tower.pt`. Holdout numbers are in `artifacts/metrics.json`.

## 2. Workflow

1. Download MovieLens with `scripts/download_data.py`.
2. Split each user's ratings by time. The latest 20% is the test set. Users with fewer than 5 ratings stay in training only. This leaves 80,672 train rows and 20,164 test rows.
3. Fit every shelf on the training rows only, then score the test likes.
4. Train the two-tower model again on all ratings and save that checkpoint for the API, so the live demo is not missing the latest ratings. The numbers in this report are from the holdout, not from that second fit.
5. Open the API. `http://127.0.0.1:8000` is a small shelf page. `http://127.0.0.1:8000/docs` is the generated OpenAPI page.

A test movie counts as relevant when its held-out rating is 4 or higher. 591 users have at least one such movie. Metrics are macro-averaged over those users at K = 10.

## 3. Methods

### Content-based

Each movie becomes a document of its genres plus the free-text tags users attached to it. `TfidfVectorizer` turns that into a vector, and cosine similarity finds neighbors.

For a user, the profile is the rating-weighted average of movies they scored 4 or higher. Recommendations are the closest unseen movies.

Asking for neighbors of *Toy Story* (movie id 1) returns *A Bug's Life*, *Toy Story 2*, *Guardians of the Galaxy Vol. 2*, and other animation and children titles. The movie-to-movie shelf is understandable. The user-level shelf is weak, and section 6 says why.

### Item-item collaborative filtering

Ratings are centered by each user's mean, so a 5 from a harsh rater is not the same as a 5 from a generous one. Each movie is a sparse vector over users. Cosine nearest neighbors (50 of them) are computed once at startup.

Neighbors of *Toy Story* are *Toy Story 2*, *Toy Story 3*, *Aladdin*, *Wallace & Gromit: The Wrong Trousers*, and *Back to the Future*.

For ranking, the score of a candidate is the sum of `similarity × how far above the user's mean the source movie was`, taken only from movies the user liked relative to their own average. Dividing by the total similarity is the right move for predicting a star rating, and that version is what RMSE uses. It is the wrong move for a top-10 list: it promotes a niche title that matched one extreme rating. The unnormalized sum is what the shelf returns.

### User-user collaborative filtering

The same centered matrix, read the other way. Each user is compared with the 40 most similar users. A candidate's rank score is the summed positive signal from those neighbors. The star-rating predictor used for RMSE is still the similarity-weighted average of the neighbors' centered ratings, added back onto the user's mean.

### Heuristics

- **Popularity.** A Bayesian average with prior strength 20 pulls movies that have two ratings toward the global mean, so a single 5.0 cannot outrank a film with many high ratings.
- **Also liked.** Among people who rated the anchor at least 4, count the other movies they also rated at least 4. Divide by `log(1 + number of ratings)` so blockbusters do not automatically win. Lists with very little support keep the rare co-occurrences instead of returning nothing.
- **Same genre.** Same first genre, ordered by the Bayesian average.
- **Recently rated.** The user's own history, newest first. **Because you watched** then runs content similarity from the latest movie they liked.

### Two-tower retrieval

This is the modern piece. Large video and shopping platforms retrieve candidates by encoding the user and the item separately, then taking a dot product. Nothing in the request has to touch the other tower, which is what makes the pattern fast at a large catalog.

- The user tower reads a learned user embedding plus a 19-dimensional genre profile (the rating-weighted mix of genres they liked).
- The item tower reads a learned movie embedding plus a multi-hot genre vector.
- Each tower is a small MLP (embedding 32, hidden 64, output 32). Outputs are L2-normalized. Training uses binary cross-entropy on the scaled dot product.
- Positives are ratings of 4 or higher. Each positive is paired with 4 random negatives. Five epochs, Adam, weight decay `1e-4`.

Training loss on the holdout fit moved from 0.474 to 0.277.

### Hybrid

Take the top 300 candidates from the two-tower model (weight 0.5), item-item CF (0.3), and the content profile (0.2). Min-max scale each list, add them, then reorder the best 80 with maximal marginal relevance (λ = 0.85) so two movies with the same genres are less likely to sit next to each other.

If the checkpoint is missing, the hybrid falls back to 0.6 item-item and 0.4 content, and a user with no history falls back to popularity.

### Cold start in the API

An unknown user id on any personal shelf returns the popularity list and sets `fallback` to `popularity`.

`POST /recommend/onboarding` takes genres, the way a short signup survey would. Each selected genre is ranked on its own (80% Bayesian popularity inside that genre, 20% the item-tower prototype), then the lists are interleaved. A single popularity sort would hide Animation behind Action blockbusters. A pure nearest-neighbor lookup in item space drifts toward obscure films that happen to sit near the genre centroid. Popularity keeps the shelf recognizable; the tower only nudges the order.

## 4. Holdout results

Relevance is a held-out rating of at least 4. Precision, recall, and nDCG are macro-averaged at 10. Diversity is the mean pairwise Jaccard distance between genre sets in the list (higher means less repetitive). Novelty is the mean self-information of the recommended titles (higher means more obscure). Coverage is the share of the 9,742-movie catalog that appears in at least one user's top 10.

| Shelf | P@10 | R@10 | nDCG@10 | Diversity | Novelty | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| User-user CF | 0.079 | 0.077 | 0.104 | 0.802 | 1.91 | 0.026 |
| Also liked | 0.076 | 0.069 | 0.095 | 0.783 | 1.69 | 0.013 |
| Hybrid | 0.066 | 0.060 | 0.080 | 0.797 | 1.81 | 0.016 |
| Two-tower | 0.061 | 0.051 | 0.076 | 0.760 | 1.78 | 0.014 |
| Popularity | 0.051 | 0.039 | 0.064 | 0.760 | 2.05 | 0.006 |
| Item-item CF | 0.050 | 0.050 | 0.066 | 0.772 | 4.71 | 0.139 |
| Because you watched | 0.009 | 0.009 | 0.012 | 0.297 | 10.41 | 0.332 |
| Content profile | 0.004 | 0.007 | 0.005 | 0.203 | 11.08 | 0.183 |

User-user CF is the best ranker on this split. The also-liked rule is close behind, which is a useful reminder that a counted co-watch graph is a serious baseline. The two-tower model beats popularity (0.061 vs 0.051 precision) but does not beat user-user CF. With only 610 users and five CPU epochs, the network has not earned the right to replace the neighbor model. The hybrid lands between them. The diversity pass costs a little precision against pure user-user CF and keeps a high diversity score (0.797).

Item-item CF matches popularity on precision and is much more willing to leave the head of the catalog (novelty 4.71, coverage 0.139). Popularity's coverage is 0.006: the same few famous titles are shown to almost everyone.

### Rating error

Predicting the star rating, not the rank:

| Predictor | RMSE | Rows it can score | Same rows, user-mean RMSE | Same rows, global-mean RMSE |
| --- | ---: | ---: | ---: | ---: |
| Always the global mean (3.51) | 1.069 | 20,164 |  |  |
| That user's training mean | 0.966 | 20,164 |  |  |
| Item-item CF | 0.948 | 10,727 | 0.938 | 1.041 |
| User-user CF | 0.953 | 15,523 | 0.962 | 1.053 |

User-user CF is a small improvement on the user's own average (0.953 vs 0.962) on the rows where a neighbor actually rated the movie. Item-item CF does not beat the user's average on its subset (0.948 vs 0.938). Both beat guessing the global mean. The honest reading is that, at this dataset size, neighbor models are better at ranking a shelf than at guessing the exact star.

## 5. Challenges, and what was done about them

### Cold start

Collaborative filtering cannot score a user who has never rated anything.

- **What the API does:** popularity, and an onboarding endpoint that takes genres.
- **Drawback:** the first session is not very personal, and a survey adds a step before the user sees a film. Some people leave.
- **What production teams usually do:** a two or three question genre pick, then switch to behavior as soon as a few plays exist. Content and popularity carry the first session. This project does that switch literally: no history means popularity; a genre list means the onboarding blend; ratings mean the personal shelves.

A new movie with no ratings can still be retrieved by the content model and by the item tower, because both see genres. It will not appear in collaborative shelves until someone rates it.

### Ethics: popularity bias and filter bubbles

Also-liked and user-user CF both lean on what similar people already liked, so famous films crowd the list. Popularity's catalog coverage of 0.006 is the extreme version. Content-only lists do the opposite and collapse into one genre (diversity 0.203).

- **What the project does:** also-liked divides by log popularity; the hybrid reranks with maximal marginal relevance; the metrics report diversity, novelty, and coverage next to precision, so a gain in clicks that comes from showing the same ten films is visible.
- **Drawback:** pushing obscure titles, or forcing genre variety, lowers precision. Content and "because you watched" show that tradeoff in the table.
- **What production teams usually do:** optimize a constrained objective (relevance plus a diversity or long-tail quota), and keep a human-reviewed blocklist for recommendations that should never be paired. A multi-armed bandit is the usual way to keep exploring without abandoning what already works. This project measures the tradeoff. It does not run a bandit, because there is no live traffic to learn from.

"Frequently bought together" has a sharper version of the same problem in retail: the co-occurrence can surface a dangerous or unwanted pairing. Here the data is movie ratings, so the concrete risk is a narrow taste bubble rather than a harmful product pair. The same fix applies: do not rank by raw co-occurrence alone, and watch diversity, not only click rate.

### Production: latency, memory, and stale tastes

Scoring every movie against every other movie on the request path is too slow.

- **What the API does:** item and user neighbors are computed once at startup and kept in memory. The two-tower model stores one vector per user and one vector per movie; a request is a dot product. There is no database call on the recommend path.
- **Drawback:** the process holds the matrices in RAM, and a new rating is invisible to the neighbor models until restart. The two-tower checkpoint is invisible to new ratings until `scripts/train_and_evaluate.py` is run again.
- **What production teams usually do:** refresh neighbors on a schedule, and at larger scale replace the exact neighbor scan with an approximate index (FAISS or a similar vector store). The API would then read precomputed vectors instead of fitting sklearn at startup.

Taste also moves. A batch retrain is the mitigation used here. The drawback is a gap between the retrain and the live shelf. A real service would add a slower full retrain and a faster near-line update for the last few hours of events.

### What business metrics would be watched in production

Offline precision cannot tell a company whether the shelf made money. With no click log, those numbers cannot be computed here. The ones to instrument on a live movie service:

- **Click-through rate** on the shelf, and **play rate** after the click.
- **Completion**, or how often the play passes a meaningful point, so a clickbait thumbnail does not look like success.
- **Retention** of users who saw the shelf versus a holdout that saw only popularity.
- **Diversity and coverage** of what was actually shown, next to precision, so a filter bubble is visible before the click rate drops.

The offline stand-ins in the table are nDCG (ranking quality), novelty, diversity, and coverage.

## 6. Why content filtering scored so poorly

Genre TF-IDF cannot separate thousands of movies that share "Action|Adventure". The user's profile points at a genre cloud, and the top 10 inside that cloud are mostly obscure titles with a slightly closer tag overlap (novelty 11.1). The right next movie is often somewhere in that cloud and almost never in the first ten. Movie-to-movie content still looks sensible, as the *Toy Story* example shows. The failure is the user-level ranker, not the representation of a single film.

A production content model would use richer text (plot, cast, reviews) or a pretrained text embedding. Genres and the sparse MovieLens tags are not enough for top-10 precision. That negative result is why the hybrid gives content only 20% of the blend.

## 7. API, tests, and continuous integration

Main routes:

- `GET /health`
- `GET /metrics` reads `artifacts/metrics.json`
- `GET /movies/search?q=`
- `GET /recommend/popular`
- `GET /recommend/user/{strategy}/{user_id}` with strategy one of `content`, `item`, `user`, `popular`, `also_liked`, `because_recent`, `recent`, `two_tower`, `hybrid`
- `GET /recommend/movie/{strategy}/{movie_id}` with strategy one of `content`, `item`, `also_liked`, `same_genre`
- `POST /recommend/onboarding` with a genre list

Unknown movies return 404. `k` outside 1–50 returns 422. An unknown user returns 200 with the popularity fallback, because that is a product case, not a bad request.

`tests/test_recommenders.py` and `tests/test_api.py` use a six-movie fixture, so CI does not download MovieLens and does not need the checkpoint. The workflow installs `requirements.txt` on Ubuntu and runs pytest.

Checked locally: 14 tests passed. The live API on port 8000 reported 9,742 movies, 100,836 ratings, and `two_tower: true`. User 1's hybrid shelf started with *The Godfather*, *The Fellowship of the Ring*, and *The Shawshank Redemption*. User 999999 received the popularity fallback. Item neighbors of movie 1 were the Toy Story sequels.

## 8. How to run

```bash
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\train_and_evaluate.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
.\.venv\Scripts\python.exe -m pytest
```

The CSV files are downloaded from GroupLens and are not part of the repository. Harper and Konstan, *The MovieLens Datasets: History and Context*, 2015.

## 9. Screenshots

The shelf page at `http://127.0.0.1:8000` after recommending for user 1, asking for Action and Animation, and looking up neighbors of movie 1.

![Movie shelf page](report/figures/shelf.png)

Swagger at `http://127.0.0.1:8000/docs`.

![Swagger endpoint list](report/figures/swagger.png)

The same Swagger page after `GET /recommend/user/hybrid/1?k=5`. The response is HTTP 200 and starts with *The Godfather*.

![Swagger response for user 1](report/figures/swagger-response.png)
