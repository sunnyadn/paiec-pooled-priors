"""Share of a benchmark's reliable differences between systems that the estimates of the deployed subject prior explain
(Section 4 and Figure 1 of the report). The prompt holds no results of the benchmark unless it is one of the eight
calibration benchmarks (data/llm/unseen_manifest/calibration_benches.json). Usage and input formats:
tools/README_known_share.md."""
import argparse, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from prior_prompt import M, prior_user, ask_cli, ask_api  # noqa: E402

META = ("provider", "release_date")


def estimate(texts, row, ask):
    subject = {"normalized_name": row["name"], **{k: row.get(k, "") for k in META}}
    user = prior_user(M._subject_desc(subject), texts[:5])   # five sample items, as in the runs behind Figure 1 (src/prior_eval_extra.py)
    for m in M.PRIOR_MODELS:   # Opus, then Sonnet and Haiku if Opus gives no number, as when deployed
        try:
            p = ask(user, m)
            if p is not None:
                return p, m
        except Exception as e:
            print(f"  {row['name']}: {m} failed ({str(e)[:80]})", file=sys.stderr)
    return None, None


def reliability(S, resp, rng):
    if resp is not None:
        R = resp[resp.name.isin(S.name)].pivot_table(index="name", columns="item", values="correct", aggfunc="mean").reindex(S.name)
        rels = []
        for _ in range(50):
            cols = rng.permutation(R.columns); h = len(cols) // 2
            r = np.corrcoef(R[cols[:h]].mean(1), R[cols[h:]].mean(1))[0, 1]; rels.append(2 * r / (1 + r))
        return float(np.mean(rels)), "split-half over items (50 splits, Spearman-Brown)"
    if "n_items" in S and S.n_items.notna().all():
        noise = np.mean(S.accuracy * (1 - S.accuracy) / (S.n_items - 1))
        return float(1 - noise / S.accuracy.var(ddof=0)), "binomial noise from n_items"
    return 1.0, "none given (rel = 1; uncorrected share, too high if the true reliability is below 1)"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--items", help="JSON list of sample question texts (needed unless --estimates is given)"); a.add_argument("--systems", required=True); a.add_argument("--responses")
    a.add_argument("--backend", choices=["cli", "api"], default="cli"); a.add_argument("--estimates"); a.add_argument("--out")
    a.add_argument("--workers", type=int, default=4, help="parallel language-model calls")
    o = a.parse_args()
    if not o.estimates and not o.items:
        a.error("--items is required unless --estimates is given")
    texts = json.load(open(o.items)) if o.items else []; S = pd.read_csv(o.systems)
    resp = pd.read_csv(o.responses) if o.responses else None   # read before any paid call
    for k in META:
        if k in S: S[k] = S[k].fillna("").astype(str)
    if o.estimates:
        S["estimate"] = S.name.map(pd.read_csv(o.estimates).set_index("name").estimate); S["answered_by"] = "cached"
    else:
        ask = {"cli": ask_cli, "api": ask_api}[o.backend]
        with ThreadPoolExecutor(o.workers) as ex:
            S["estimate"], S["answered_by"] = zip(*ex.map(lambda r: estimate(texts, r, ask), S.to_dict("records")))
    if o.out: S[["name", "estimate", "answered_by"]].to_csv(o.out, index=False)   # estimates only, no measured accuracies
    n0 = len(S); S = S.dropna(subset=["estimate"]).reset_index(drop=True); S["estimate"] = S.estimate.astype(float)
    if len(S) < n0:
        print(f"warning: {n0 - len(S)} of {n0} systems have no estimate and are left out", file=sys.stderr)
    if len(S) < 2 or S.accuracy.nunique() < 2:
        sys.exit("error: need at least two systems with different accuracies")
    if not (S.accuracy.between(0, 1).all() and S.estimate.between(0, 1).all()):
        sys.exit("error: accuracies and estimates must be fractions between 0 and 1")
    rng = np.random.default_rng(0)
    rel, how = reliability(S, resp, rng)
    if not np.isfinite(rel) or rel <= 0:
        sys.exit(f"error: reliability {rel} is not a positive number ({how}); check --responses or n_items")
    y, e = S.accuracy.values, S.estimate.values
    K = lambda i: (1 - np.var((e[i] - y[i]) - (e[i] - y[i]).mean()) / (rel * np.var(y[i]))) if np.var(y[i]) > 0 else np.nan
    print(f"systems {len(S)}, reliability {rel:.3f} ({how})")
    lo = hi = np.nan
    if len(S) >= 5:
        lo, hi = np.nanpercentile([K(rng.integers(0, len(S), len(S))) for _ in range(2000)], [5, 95])
    ci = f"90% interval {100 * lo:.0f} to {100 * hi:.0f}" if np.isfinite(lo) else "no interval with fewer than 5 systems"
    print(f"share of the reliable differences between systems explained by the estimates: {100 * K(np.arange(len(S))):.0f}% ({ci})")
    I, J = np.triu_indices(len(S), 1); keep = y[I] != y[J]; I, J = I[keep], J[keep]; dy = y[I] - y[J]
    agree = lambda d: np.mean(np.where(d * dy > 0, 1.0, np.where(d == 0, 0.5, 0.0)))
    if len(I):
        line = f"pairs of systems ordered correctly: {100 * agree(e[I] - e[J]):.0f}%"
        if "release_date" in S and (S.release_date.str.len() >= 7).all():
            t = pd.to_datetime(S.release_date.str[:10], format="mixed", errors="coerce")
            if t.notna().all():
                t = t.values
                line += f" (ordering by release date: {100 * agree((t[I] - t[J]).astype(float)):.0f}%)"
        print(line)
    if len(S) < 25:
        print("warning: fewer than 25 systems; per-benchmark shares were unstable below this size in the report", file=sys.stderr)


if __name__ == "__main__":
    main()
