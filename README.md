# Movie Recommender

Type a movie, get similar movies. Built on MovieLens 20M with two approaches: item-based collaborative filtering (cosine similarity) and matrix factorization (ALS), compared side by side.

## Tech Stack
Python, pandas, NumPy, SciPy (sparse matrices), matplotlib

## Dataset
[MovieLens 20M (Kaggle)](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset): 20,000,263 ratings from 138,493 users on 26,744 movies. Only 0.54% of the user x movie matrix is filled; a dense matrix would need about 15 GB, so everything uses sparse matrices. The CSV files are not included in this repo.

After keeping movies with at least 100 ratings: 19,706,281 ratings, 138,493 users, 8,546 movies. A random 10% of ratings (1,968,464) was held out for testing.

## Approach
1. **Item-based filtering, raw cosine:** movies are vectors of user ratings; similar movies have similar rating vectors.
2. **Item-based filtering, centered cosine:** each user's average rating is subtracted first, so a 4 from a harsh rater counts for more than a 4 from someone who rates everything high. Both versions shrink similarity when few users rated both movies.
3. **Matrix factorization (ALS):** rating = global mean + user bias + movie bias + (user taste vector . movie taste vector), with 40 hidden factors, 10 iterations, trained on the 90% training split. Similar movies are the ones whose taste vectors point in the same direction (cosine similarity).

## Rating prediction error (held-out 10%, lower is better)

| Model | Test RMSE |
|---|---|
| Global mean | 1.0498 |
| Baseline (mean + user bias + item bias) | 0.8578 |
| ALS matrix factorization | **0.8125** |

![Rating distribution and ALS convergence](als_convergence.png)

The user and movie biases alone cut the error from 1.05 to 0.858. The learned taste vectors improve on that by a further 5.3%. The error was still improving very slowly at iteration 10 (0.8128 to 0.8125).

## Top 10 for "Toy Story (1995)"

| # | Raw cosine | Centered cosine | Matrix factorization |
|---|---|---|---|
| 1 | Star Wars: Episode IV - A New Hope | Toy Story 2 | Toy Story 2 |
| 2 | Independence Day | Monsters, Inc. | Toy Story 3 |
| 3 | Star Wars: Episode VI - Return of the Jedi | Finding Nemo | A Bug's Life |
| 4 | Toy Story 2 | Raiders of the Lost Ark | The Incredibles |
| 5 | Back to the Future | Star Wars: Episode IV - A New Hope | Monsters, Inc. |
| 6 | Forrest Gump | Aladdin | Ratatouille |
| 7 | Aladdin | The Lion King | Finding Nemo |
| 8 | Mission: Impossible | Back to the Future | Antz |
| 9 | Jurassic Park | The Shawshank Redemption | Up |
| 10 | The Lion King | Star Wars: Episode V - The Empire Strikes Back | Aladdin |

(Titles shortened.) Matrix factorization returns almost only animated and family films, including all three expected results: Toy Story 2, Monsters, Inc. and A Bug's Life.

Other queries, matrix factorization top results:
- **The Matrix:** Unbreakable, The Dark Knight, Batman Begins, Inception, The Dark Knight Rises
- **Pulp Fiction:** Reservoir Dogs, Kill Bill Vol. 1 and 2, True Romance, Inglourious Basterds
- **Titanic:** the 1953 film Titanic (see limitations), Ghost, Mrs. Doubtfire, Jerry Maguire, Pretty Woman

## What I learned
- **Raw cosine is dominated by popularity.** The same blockbusters (Forrest Gump, Back to the Future, Star Wars, Jurassic Park, The Shawshank Redemption) show up for completely different queries, such as Toy Story, Pulp Fiction and Titanic.
- **Centering ratings by user helps a bit** (Toy Story 2, Monsters, Inc. and Finding Nemo move to the top for Toy Story), but widely loved films such as The Shawshank Redemption still leak in.
- **Matrix factorization gave the most topical lists** here: animation for Toy Story, Tarantino-style crime for Pulp Fiction, modern sci-fi/action thrillers for The Matrix. The hidden taste vectors group movies by what the same people like, not by how popular they are.
- RMSE measures how well ratings are predicted, not how good a top-10 list is. A good rating predictor is not automatically a good recommender.

## Limitations
- **The recommendation quality was judged by eye on four movies.** No ranking metric such as precision@10 or hit rate was computed.
- **Titanic's top match under matrix factorization is the 1953 film of the same name**, which is not a real taste link. A possible explanation is that a movie with relatively few ratings gets a noisier vector, but I did not verify this.
- The data ends in 2015, so there are no recent movies, and movies with fewer than 100 ratings were dropped. New users and new movies (cold start) are not handled.
- Hyperparameters (40 factors, lambda 0.1, 10 iterations) were not tuned; single random split with one seed.
- Titles in the console output were truncated at 42 characters.

## Run
```bash
pip install -r requirements.txt
python movie_recommender.py          # needs rating.csv and movie.csv; trains in a few minutes
python recommend.py "Toy Story"      # instant lookup from saved vectors, no dataset needed
```
`movie_vectors.npz` (the learned movie taste vectors) is included in the repo, so `recommend.py` works without downloading the dataset.
