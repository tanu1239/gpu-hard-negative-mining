#!/usr/bin/env python3
"""
Preprocessing for pruned exact search, plus a CPU check of how much the pruning skips.

For each cluster count C this script:
  1. normalizes the embeddings (dropping zero vectors) and runs k-means,
  2. reorders candidates by cluster, then by distance to their centroid (d_c),
  3. writes the layout as raw binaries for the CUDA code (unless --no-write),
  4. simulates the pruned exact search on the CPU and checks it against brute force.

Usage:
  python3 prep.py                                    # GloVe, C = 256,1024,4096
  python3 prep.py --clusters 1024 --n-init 1,4,16    # one cluster count, several init sizes
  python3 prep.py --random --no-write                # random unit vectors, same shape (expect ~no pruning)

Pruning (all vectors unit length, so ||q - c||^2 = 2 - 2 q.c):
  tau  = k-th best score found while scanning the n_init clusters nearest to q
  rho  = sqrt(2 - 2 tau), the matching distance; a candidate can only make the top k if ||q - c|| <= rho
  cluster level: skip cluster if ||q - mu|| - r > rho + eps
  point level:   only candidates with ||q - mu|| - rho - eps <= d_c <= ||q - mu|| + rho + eps can qualify

Output files in <out>/<name>_C<C>/ (little-endian, no headers; sizes in meta.txt):
  candidates.f32   N x D   candidates in sorted order (by cluster, then d_c)
  cand_ids.i32     N       original row in the source file for each sorted candidate
  cand_labels.i32  N       label of each sorted candidate
  dc.f32           N       distance from each sorted candidate to its centroid
  offsets.i32      C + 1   cluster c owns sorted rows [offsets[c], offsets[c+1])
  centroids.f32    C x D
  radii.f32        C       max d_c within each cluster (0 if empty)
  queries.f32      Q x D
  query_labels.i32 Q
  meta.txt         key=value lines: source, N, D, C, Q, num_labels, seed
"""
import argparse
import os
import time

import numpy as np


def load_glove(path):
    import h5py
    with h5py.File(path, "r") as f:
        X = np.asarray(f["train"], dtype=np.float32)
        Q = np.asarray(f["test"], dtype=np.float32)
    return X, Q


def normalize(X, what):
    """Scale rows to unit length, dropping zero rows. Returns (rows, kept original indices)."""
    norms = np.linalg.norm(X, axis=1)
    keep = np.nonzero(norms > 0)[0]
    if len(keep) < len(X):
        print(f"  dropped {len(X) - len(keep)} zero {what} vectors")
    return (X[keep] / norms[keep, None]).astype(np.float32), keep.astype(np.int32)


def nearest_centroid(X, cent):
    """Index of the closest centroid for each row of X (rows are unit length)."""
    cn = (cent * cent).sum(1)
    out = np.empty(len(X), np.int32)
    chunk = max(1024, (1 << 26) // len(cent))  # keep the distance block around 256 MB
    for s in range(0, len(X), chunk):
        d = cn[None, :] - 2.0 * (X[s:s + chunk] @ cent.T)  # ||x||^2 = 1 is constant, omitted
        out[s:s + chunk] = d.argmin(1)
    return out


def cluster_sums(X, assign, C):
    """Per-cluster sums of rows and member counts."""
    order = np.argsort(assign, kind="stable")
    counts = np.bincount(assign, minlength=C)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    sums = np.zeros((C, X.shape[1]), np.float64)
    nz = np.nonzero(counts)[0]
    sums[nz] = np.add.reduceat(X[order], starts[nz], axis=0)
    return sums, counts


def kmeans(X, C, iters, rng):
    """Lloyd's k-means trained on a random sample (assignment of all points happens later)."""
    sample = min(len(X), max(100_000, 50 * C))
    S = X[rng.choice(len(X), sample, replace=False)]
    cent = S[rng.choice(len(S), C, replace=False)].copy()
    for _ in range(iters):
        sums, counts = cluster_sums(S, nearest_centroid(S, cent), C)
        empty = counts == 0
        cent = (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)
        if empty.any():  # restart empty clusters at random sample points
            cent[empty] = S[rng.choice(len(S), int(empty.sum()), replace=False)]
    return cent


def build_layout(X, ids, labels, cent):
    """Assign every candidate, recompute centroids as member means, sort by (cluster, d_c)."""
    C = len(cent)
    assign = nearest_centroid(X, cent)
    sums, counts = cluster_sums(X, assign, C)
    cent = cent.copy()
    nz = counts > 0
    cent[nz] = (sums[nz] / counts[nz, None]).astype(np.float32)

    dc = np.empty(len(X), np.float32)
    for s in range(0, len(X), 1 << 18):
        dc[s:s + (1 << 18)] = np.linalg.norm(X[s:s + (1 << 18)] - cent[assign[s:s + (1 << 18)]], axis=1)

    order = np.lexsort((dc, assign))  # primary key: cluster, secondary: d_c
    offsets = np.zeros(C + 1, np.int64)
    offsets[1:] = np.cumsum(counts)
    dc_sorted = dc[order]
    radii = np.zeros(C, np.float32)
    radii[nz] = dc_sorted[offsets[1:][nz] - 1]  # last member of each cluster is the farthest

    cid_sorted = assign[order].astype(np.float64)
    return {
        "X": X[order],
        "ids": ids[order],
        "labels": labels[order],
        "dc": dc_sorted,
        "offsets": offsets,
        "cent": cent,
        "cent_norm2": (cent * cent).sum(1),
        "radii": radii,
        # cluster * 4 + d_c is increasing over the sorted rows (d_c <= 2), so one global
        # searchsorted finds the d_c range inside any cluster
        "key": cid_sorted * 4.0 + dc_sorted.astype(np.float64),
        "sizes": counts,
    }


def write_layout(out_dir, L, Q, qlab, meta):
    os.makedirs(out_dir, exist_ok=True)
    files = {
        "candidates.f32": L["X"].astype("<f4"),
        "cand_ids.i32": L["ids"].astype("<i4"),
        "cand_labels.i32": L["labels"].astype("<i4"),
        "dc.f32": L["dc"].astype("<f4"),
        "offsets.i32": L["offsets"].astype("<i4"),
        "centroids.f32": L["cent"].astype("<f4"),
        "radii.f32": L["radii"].astype("<f4"),
        "queries.f32": Q.astype("<f4"),
        "query_labels.i32": qlab.astype("<i4"),
    }
    for name, arr in files.items():
        arr.tofile(os.path.join(out_dir, name))
    with open(os.path.join(out_dir, "meta.txt"), "w") as f:
        for key, val in meta.items():
            f.write(f"{key}={val}\n")
    print(f"  wrote {out_dir}/")


def ranges_to_indices(starts, ends):
    """Concatenate np.arange(s, e) for every (s, e) pair, vectorized."""
    lens = ends - starts
    total = int(lens.sum())
    if total == 0:
        return np.empty(0, np.int64)
    seg_start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    return np.repeat(starts - seg_start, lens) + np.arange(total)


def prune_one(s_row, dq_row, L, k, init, tau, eps):
    """
    Candidate rows the pruned search would scan for one query: all rows of the init clusters,
    plus rows of the other clusters whose d_c falls in the triangle-inequality interval.
    Returns (row indices scanned, clusters touched outside init).
    """
    off = L["offsets"]
    init_rows = ranges_to_indices(off[init], off[init + 1])

    rho = np.inf if tau == -np.inf else np.sqrt(max(0.0, 2.0 - 2.0 * tau))
    rest = np.ones(len(dq_row), bool)
    rest[init] = False
    alive = np.nonzero(rest & (dq_row - L["radii"] <= rho + eps))[0]

    lo = np.clip(dq_row[alive] - rho - eps, 0.0, 3.0)
    hi = np.clip(dq_row[alive] + rho + eps, 0.0, 3.0)
    base = alive.astype(np.float64) * 4.0
    starts = np.searchsorted(L["key"], base + lo, side="left")
    ends = np.searchsorted(L["key"], base + hi, side="right")
    scan_rows = ranges_to_indices(starts, ends)
    return np.concatenate([init_rows, scan_rows]), int((ends > starts).sum())


def topk_scores(s, k):
    """Top-k values of s in descending order."""
    if len(s) <= k:
        return np.sort(s)[::-1]
    return np.sort(np.partition(s, len(s) - k)[len(s) - k:])[::-1]


def simulate(L, Q, qlab, k, n_inits, eps, chunk=32):
    """Run the pruned search on the CPU for every query in Q and collect statistics."""
    N, C = len(L["X"]), len(L["cent"])
    stats = {n: {"points": [], "init_points": [], "clusters": [], "exact": 0} for n in n_inits}
    stats["oracle"] = {"points": [], "init_points": [], "clusters": [], "exact": 0}

    for s in range(0, len(Q), chunk):
        Qc, lc = Q[s:s + chunk], qlab[s:s + chunk]
        S = Qc @ L["X"].T
        S[lc[:, None] == L["labels"][None, :]] = -np.inf  # same-label candidates are not negatives
        Dq = np.sqrt(np.maximum(0.0, 1.0 + L["cent_norm2"][None, :] - 2.0 * (Qc @ L["cent"].T)))

        for i in range(len(Qc)):
            s_row, dq_row = S[i], Dq[i]
            true_top = topk_scores(s_row, k)
            order = np.argsort(dq_row)

            runs = [(n, order[:n], None) for n in n_inits]
            # oracle: the best possible threshold (the true k-th score), no init clusters
            runs.append(("oracle", order[:0], true_top[-1]))

            for name, init, tau in runs:
                if tau is None:
                    off = L["offsets"]
                    init_scores = s_row[ranges_to_indices(off[init], off[init + 1])]
                    tau = topk_scores(init_scores, k)[-1] if len(init_scores) >= k else -np.inf
                    assert tau <= true_top[-1], "initial threshold above the true k-th score"
                rows, touched = prune_one(s_row, dq_row, L, k, init, tau, eps)
                st = stats[name]
                st["points"].append(len(rows) / N)
                st["init_points"].append(L["sizes"][init].sum() / N)
                st["clusters"].append((len(init) + touched) / C)
                st["exact"] += np.array_equal(topk_scores(s_row[rows], k), true_top)
    return stats


def print_stats(stats, n_queries):
    print(f"  {'init clusters':>13}  {'points scanned':>14}  {'(median)':>8}  {'in init':>8}  "
          f"{'clusters touched':>16}  {'exact':>9}")
    for name, st in stats.items():
        label = "oracle tau" if name == "oracle" else str(name)
        print(f"  {label:>13}  {100 * np.mean(st['points']):13.2f}%  {100 * np.median(st['points']):7.2f}%  "
              f"{100 * np.mean(st['init_points']):7.2f}%  {100 * np.mean(st['clusters']):15.2f}%  "
              f"{st['exact']:>4}/{n_queries}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hdf5", default="glove-100-angular.hdf5")
    p.add_argument("--random", action="store_true", help="random unit vectors instead of the HDF5 file")
    p.add_argument("--random-n", type=int, default=1_183_514, help="candidates for --random")
    p.add_argument("--random-d", type=int, default=100, help="dimension for --random")
    p.add_argument("--clusters", default="256,1024,4096", help="comma-separated cluster counts")
    p.add_argument("--n-init", default="1,4,16", help="comma-separated counts of nearest clusters scanned for tau")
    p.add_argument("-k", type=int, default=10, help="negatives per query")
    p.add_argument("--check-queries", type=int, default=200, help="queries simulated on the CPU")
    p.add_argument("--kmeans-iters", type=int, default=20)
    p.add_argument("--num-labels", type=int, default=100)
    p.add_argument("--eps", type=float, default=1e-4, help="slack on distance bounds for float rounding")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data")
    p.add_argument("--no-write", action="store_true", help="only run the simulation")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    if args.random:
        name, source = "random", "random"
        X = rng.standard_normal((args.random_n, args.random_d), dtype=np.float32)
        Q = rng.standard_normal((10_000, args.random_d), dtype=np.float32)
    else:
        name, source = os.path.splitext(os.path.basename(args.hdf5))[0], args.hdf5
        X, Q = load_glove(args.hdf5)
    X, ids = normalize(X, "candidate")
    Q, _ = normalize(Q, "query")
    labels = rng.integers(0, args.num_labels, len(X)).astype(np.int32)
    qlab = rng.integers(0, args.num_labels, len(Q)).astype(np.int32)
    N, D = X.shape
    print(f"{name}: N={N} D={D} queries={len(Q)} k={args.k}  ({time.time() - t0:.1f}s)")

    n_inits = [int(x) for x in args.n_init.split(",")]
    nq = min(args.check_queries, len(Q))
    for C in [int(x) for x in args.clusters.split(",")]:
        print(f"\n== C={C} (avg {N // C} candidates per cluster) ==")
        t = time.time()
        cent = kmeans(X, C, args.kmeans_iters, rng)
        L = build_layout(X, ids, labels, cent)
        print(f"  k-means + layout: {time.time() - t:.1f}s   "
              f"radius mean={L['radii'].mean():.3f} max={L['radii'].max():.3f}   "
              f"empty clusters={(L['sizes'] == 0).sum()}")

        if not args.no_write:
            meta = {"source": source, "N": N, "D": D, "C": C, "Q": len(Q),
                    "num_labels": args.num_labels, "seed": args.seed}
            write_layout(os.path.join(args.out, f"{name}_C{C}"), L, Q, qlab, meta)

        t = time.time()
        stats = simulate(L, Q[:nq], qlab[:nq], args.k, [n for n in n_inits if n <= C], args.eps)
        print(f"  simulated {nq} queries in {time.time() - t:.1f}s")
        print_stats(stats, nq)


if __name__ == "__main__":
    main()
