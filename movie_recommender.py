
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")                      # save figures, don't block with windows
import matplotlib.pyplot as plt

DATA_DIR = "."
MIN_MOVIE_RATINGS = 100    # drop movies with fewer ratings (too little signal, keeps it fast)
TEST_FRAC = 0.10           # random 10% of ratings held out to measure prediction error
SHRINK = 50                # similarity shrinkage: trust a similarity less if few users rated both
FACTORS = 40               # size of the hidden taste vector
LAMBDA = 0.1               # ALS regularization (not tuned)
ITERS = 10                 # ALS iterations
SEED = 42


def find_file(*names):
    for n in names:
        p = os.path.join(DATA_DIR, n)
        if os.path.exists(p):
            return p
    raise SystemExit(f"Could not find any of {names} in '{DATA_DIR}'")


# ---------------------------------------------------------------
# STEP 1: Load
# ---------------------------------------------------------------
ratings = pd.read_csv(find_file("rating.csv", "ratings.csv"),
                      usecols=["userId", "movieId", "rating"],
                      dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32})
movies = pd.read_csv(find_file("movie.csv", "movies.csv"), usecols=["movieId", "title", "genres"])
n_all, nu_all, nm_all = len(ratings), ratings["userId"].nunique(), ratings["movieId"].nunique()
print(f"Ratings: {n_all:,} | Users: {nu_all:,} | Movies rated: {nm_all:,}")
print(f"Matrix density: {n_all / (nu_all * nm_all) * 100:.2f}% filled "
      f"(a dense users x movies matrix would need ~{nu_all * nm_all * 4 / 1e9:.0f} GB, so we use a sparse one)")

# ---------------------------------------------------------------
# STEP 2: Keep movies with enough ratings, build integer ids, split train/test
# ---------------------------------------------------------------
counts = ratings["movieId"].value_counts()
ratings = ratings[ratings["movieId"].isin(counts[counts >= MIN_MOVIE_RATINGS].index)]
i_codes, movie_ids = pd.factorize(ratings["movieId"], sort=True)
u_codes, user_ids = pd.factorize(ratings["userId"], sort=True)
u_all = u_codes.astype(np.int32)
i_all = i_codes.astype(np.int32)
r_all = ratings["rating"].to_numpy(np.float32)
n_users, n_items = len(user_ids), len(movie_ids)
del ratings
titles = movies.set_index("movieId").loc[movie_ids, "title"].to_numpy()
item_counts_all = np.bincount(i_all, minlength=n_items)
print(f"After keeping movies with >= {MIN_MOVIE_RATINGS} ratings: "
      f"{len(r_all):,} ratings, {n_users:,} users, {n_items:,} movies")

rating_values = pd.Series(r_all).value_counts().sort_index()

rng = np.random.default_rng(SEED)
is_test = rng.random(len(r_all)) < TEST_FRAC
u_tr, i_tr, r_tr = u_all[~is_test], i_all[~is_test], r_all[~is_test]
u_te, i_te, r_te = u_all[is_test], i_all[is_test], r_all[is_test]
print(f"Train ratings: {len(r_tr):,} | Held-out test ratings: {len(r_te):,}")

# ---------------------------------------------------------------
# STEP 3: Item-based collaborative filtering (cosine similarity)
# Movies are rows, users are columns. Two versions:
#   raw      : cosine on the ratings as they are (popular movies tend to win)
#   centered : subtract each user's mean first ("adjusted cosine"), so a 4 from a harsh
#              rater counts more than a 4 from someone who rates everything high
# ---------------------------------------------------------------
user_cnt = np.bincount(u_tr, minlength=n_users)
user_mean = np.bincount(u_tr, weights=r_tr, minlength=n_users) / np.maximum(user_cnt, 1)


def l2_normalize_rows(M):
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return (sp.diags(1.0 / norms) @ M).tocsr().astype(np.float32)


shape_iu = (n_items, n_users)
M_raw = l2_normalize_rows(sp.csr_matrix((r_tr, (i_tr, u_tr)), shape=shape_iu))
M_cen = sp.csr_matrix((r_tr - user_mean[u_tr], (i_tr, u_tr)), shape=shape_iu)
M_cen.eliminate_zeros()
M_cen = l2_normalize_rows(M_cen)
B = sp.csr_matrix((np.ones(len(r_tr), np.float32), (i_tr, u_tr)), shape=shape_iu)  # who rated what


def find_movie(query):
    s = pd.Series(titles)
    hits = s[s.str.contains(query, case=False, regex=False)].index
    if len(hits) == 0:
        return None
    return int(max(hits, key=lambda j: item_counts_all[j]))     # most-rated match


def top_similar(scores, idx, n=10):
    scores = scores.copy()
    scores[idx] = -np.inf
    top = np.argpartition(-scores, n)[:n]
    return top[np.argsort(-scores[top])]


def item_cf_scores(M_norm, idx):
    sims = (M_norm @ M_norm[idx].T).toarray().ravel()
    co = (B @ B[idx].T).toarray().ravel()               # users who rated both movies
    return sims * co / (co + SHRINK)

# ---------------------------------------------------------------
# STEP 4: Matrix factorization with ALS
# Prediction = mu + user_bias + item_bias + (taste_user . taste_movie)
# ---------------------------------------------------------------
mu = float(r_tr.mean())
item_cnt = np.bincount(i_tr, minlength=n_items)
b_i = np.bincount(i_tr, weights=r_tr - mu, minlength=n_items) / (item_cnt + 5)
res1 = r_tr - mu - b_i[i_tr]
b_u = np.bincount(u_tr, weights=res1, minlength=n_users) / (user_cnt + 10)
resid = (r_tr - (mu + b_u[u_tr] + b_i[i_tr])).astype(np.float32)   # what biases cannot explain
base_te = mu + b_u[u_te] + b_i[i_te]


def rmse(pred, y):
    return float(np.sqrt(np.mean((np.clip(pred, 0.5, 5.0) - y) ** 2)))


def dot_pairs(P, Q, u, i, chunk=250_000):
    out = np.empty(len(u))
    for s in range(0, len(u), chunk):
        out[s:s + chunk] = np.einsum("ij,ij->i", P[u[s:s + chunk]], Q[i[s:s + chunk]])
    return out


def solve_side(R, other, lam):
    """Solve every row's taste vector with the other side fixed (ridge regression per row)."""
    k = other.shape[1]
    out = np.zeros((R.shape[0], k))
    eye = np.eye(k)
    ip, ix, dt = R.indptr, R.indices, R.data
    for r in range(R.shape[0]):
        s, e = ip[r], ip[r + 1]
        if e == s:
            continue
        V = other[ix[s:e]]
        A = V.T @ V + lam * (e - s) * eye
        out[r] = np.linalg.solve(A, V.T @ dt[s:e])
    return out


R_ui = sp.csr_matrix((resid, (u_tr, i_tr)), shape=(n_users, n_items))
R_iu = R_ui.T.tocsr()
Q = rng.normal(0, 0.1, (n_items, FACTORS))
hist = []
print(f"\nTraining ALS: {FACTORS} hidden factors, {ITERS} iterations")
for it in range(1, ITERS + 1):
    t = time.time()
    P = solve_side(R_ui, Q, LAMBDA)
    Q = solve_side(R_iu, P, LAMBDA)
    test_rmse = rmse(base_te + dot_pairs(P, Q, u_te, i_te), r_te)
    hist.append(test_rmse)
    print(f"  iter {it:02d} | test RMSE {test_rmse:.4f} | {time.time() - t:.0f}s")

res = pd.DataFrame({"Test RMSE": [rmse(np.full(len(r_te), mu), r_te),
                                  rmse(base_te, r_te), hist[-1]]},
                   index=["Global mean", "Baseline (mean + user bias + item bias)", "ALS matrix factorization"])
print("\n=== RATING PREDICTION ERROR (held-out 10%, lower is better) ===")
print(res.round(4).to_string())
res.round(4).to_csv("results.csv")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar(rating_values.index.astype(str), rating_values.values)
ax[0].set_title("How people rate (count per star value)"); ax[0].set_xlabel("Rating")
ax[1].plot(range(1, ITERS + 1), hist, marker="o", label="ALS")
ax[1].axhline(res.iloc[1, 0], color="gray", ls="--", label="Bias-only baseline")
ax[1].set_title("Held-out RMSE per ALS iteration"); ax[1].set_xlabel("Iteration"); ax[1].legend()
plt.tight_layout(); plt.savefig("als_convergence.png", dpi=150); plt.close()

# ---------------------------------------------------------------
# STEP 5: Recommendations - three methods side by side
# ---------------------------------------------------------------
Qn = (Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9))


np.savez_compressed("movie_vectors.npz", vectors=Qn.astype(np.float32), titles=titles.astype(str),
                    n_ratings=item_counts_all.astype(np.int32))


def recommend(query, n=10):
    idx = find_movie(query)
    if idx is None:
        print(f"\n(no movie matches '{query}', skipping)")
        return
    lists = {
        "Raw cosine": top_similar(item_cf_scores(M_raw, idx), idx, n),
        "Centered cosine": top_similar(item_cf_scores(M_cen, idx), idx, n),
        "Matrix factorization": top_similar(Qn @ Qn[idx], idx, n),
    }
    print(f"\n=== Top {n} movies similar to: {titles[idx]} ===")
    table = pd.DataFrame({k: [str(titles[j])[:42] for j in v] for k, v in lists.items()},
                         index=range(1, n + 1))
    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print(table.to_string())


for q in ["Toy Story", "Matrix", "Pulp Fiction", "Titanic"]:
    recommend(q)

print("\nSaved: results.csv, als_convergence.png, movie_vectors.npz (use recommend.py for instant lookups)")