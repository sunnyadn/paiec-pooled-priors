"""Share of a benchmark's reliable differences between systems that the deployed subject prior anticipates before
the benchmark is run (Appendix A of the report). Usage and input formats: tools/README_known_share.md."""
import argparse, json, os, re, subprocess, sys, urllib.request
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "submission"))
import model as M  # noqa: E402  (PRIOR_PROMPT, _ANCHOR_TXT, _subject_desc, PRIOR_MODELS)

ASK = "\n\nReply with only one number from 0 to 100: the percentage of this benchmark's items this system answers correctly."


def user_message(texts, subject):
    body = "\n\n".join("<item>\n" + t[:600] + "\n</item>" for t in texts[:5])
    head = (M._ANCHOR_TXT + "\n\nNow the benchmark to estimate:\n\n") if M.ANCHORS else ""
    return head + body + "\n\n" + M._subject_desc(subject) + ASK


def parse(text):
    nums = re.findall(r"\d+(?:\.\d+)?", text or "")
    return min(100.0, max(0.0, float(nums[-1]))) / 100.0 if nums else None


def ask_cli(user, model):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))}
    r = subprocess.run(["claude", "-p", "--safe-mode", "--no-session-persistence", "--model", model, "--system-prompt",
                        M.PRIOR_PROMPT, "--tools", "", "--effort", "low", "--output-format", "json"],
                       input=user, capture_output=True, text=True, timeout=300, cwd="/tmp", env=env)
    d = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    return None if d.get("is_error") else parse(d.get("result"))


def ask_api(user, model):
    key = os.environ["ANTHROPIC_API_KEY"]
    req = urllib.request.Request("https://api.anthropic.com/v1/messages",
        data=json.dumps({"model": model, "max_tokens": 2048, "output_config": {"effort": "low"}, "system": M.PRIOR_PROMPT,
                         "messages": [{"role": "user", "content": user}]}).encode(),
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=120))
    return parse("".join(b.get("text", "") for b in out.get("content", [])))


def estimate(texts, row, backend):
    subject = {"normalized_name": row["name"], "provider": row.get("provider", ""), "release_date": row.get("release_date", "")}
    user = user_message(texts, subject)
    for m in M.PRIOR_MODELS:   # Opus, then Sonnet and Haiku if Opus gives no number, as when deployed
        try:
            p = (ask_cli if backend == "cli" else ask_api)(user, m)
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
    return 1.0, "none given (rel = 1; the share is a lower bound)"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--items", required=True); a.add_argument("--systems", required=True); a.add_argument("--responses")
    a.add_argument("--backend", choices=["cli", "api"], default="cli"); a.add_argument("--estimates"); a.add_argument("--out")
    o = a.parse_args()
    texts = json.load(open(o.items)); S = pd.read_csv(o.systems).fillna("")
    S["accuracy"] = S.accuracy.astype(float)
    if "n_items" in S: S["n_items"] = pd.to_numeric(S.n_items, errors="coerce")
    if o.estimates:
        E = pd.read_csv(o.estimates).set_index("name").estimate; S["estimate"] = S.name.map(E); S["answered_by"] = "cached"
    else:
        got = [estimate(texts, r, o.backend) for r in S.to_dict("records")]
        S["estimate"] = [g[0] for g in got]; S["answered_by"] = [g[1] for g in got]
    if o.out: S[["name", "estimate", "answered_by", "accuracy"]].to_csv(o.out, index=False)
    S = S.dropna(subset=["estimate"]).reset_index(drop=True); S["estimate"] = S.estimate.astype(float)
    rng = np.random.default_rng(0)
    resp = pd.read_csv(o.responses) if o.responses else None
    rel, how = reliability(S, resp, rng)
    y, e = S.accuracy.values, S.estimate.values
    K = lambda i: 1 - np.var((e[i] - y[i]) - (e[i] - y[i]).mean()) / (rel * np.var(y[i]))
    idx = np.arange(len(S)); boots = [K(rng.integers(0, len(S), len(S))) for _ in range(2000)]
    lo, hi = np.nanpercentile(boots, [5, 95]) if len(S) >= 5 else (np.nan, np.nan)
    print(f"systems {len(S)}, reliability {rel:.3f} ({how})")
    print(f"share known before the benchmark is run: {100 * K(idx):.0f}% (90% interval {100 * lo:.0f} to {100 * hi:.0f})")
    pairs = [(i, j) for i in idx for j in idx if i < j and y[i] != y[j]]
    if pairs:
        ok = np.mean([1.0 if (e[i] - e[j]) * (y[i] - y[j]) > 0 else 0.5 if e[i] == e[j] else 0.0 for i, j in pairs])
        line = f"pairs of systems ordered correctly: {100 * ok:.0f}%"
        if "release_date" in S and (S.release_date.astype(str).str.len() >= 7).all():
            t = pd.to_datetime(S.release_date.astype(str).str[:10], errors="coerce").values
            okd = np.mean([1.0 if (t[i] - t[j]).astype(float) * (y[i] - y[j]) > 0 else 0.5 if t[i] == t[j] else 0.0 for i, j in pairs])
            line += f" (ordering by release date: {100 * okd:.0f}%)"
        print(line)
    if len(S) < 25:
        print("warning: fewer than 25 systems; per-benchmark shares were unstable below this size in the report", file=sys.stderr)


if __name__ == "__main__":
    main()
