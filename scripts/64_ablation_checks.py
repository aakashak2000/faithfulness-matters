"""Step 64: ablation checks (written 2026-12-10, after all earlier results were known;
everything here is post hoc and exploratory). No earlier definition is changed. The step 43 swap routine (audit_common.core2) is reused
unchanged. Gates are retrained with the same seeds and recipe as step 42 (M1: seeds 0-9, M5: seeds 0-2), because data/audit_cache is not
in this local copy; the data are the public-MELD rebuild (data/dataset.pt built from results/strong_audio_row_map.csv). The script first
reproduces the committed headline numbers on this rebuild and prints the differences, so every new number can be read next to them.

Part A (explanations, weight, distinctiveness and masking). Target: the primary swap winner (class-prior correction on, gate recomputed per donor,
full donor pool). Each explanation names text or audio per clip; we report its agreement with the target:
  gate        w > 0.5                                  (the learned gate, as in the report)
  shuf_gate   w' > 0.5, w' = w permuted across clips   (explanation-level shuffle, 20 permutations per gate; the model is not changed)
  const_text  always text                              (a constant gate above 0.5)
  wd          w |d_t| > (1 - w) |d_a|                  (weight times distinctiveness, d at the corrected predicted class c)
  shuf_wd     w' |d_t| > (1 - w') |d_a|                (same d, shuffled weights, 20 permutations per gate)
  half_d      |d_t| > |d_a|                            (a constant 0.5 gate times distinctiveness)
  fixed_d     m |d_t| > (1 - m) |d_a|, m = the gate's mean weight on dev (one fixed weight, chosen without test data)
  mask        masking one input: replace the clip's text (or audio) embedding, including the gate's input, with the mean embedding
              of the 8,004 donor clips; recompute gate and corrected prediction; the input whose masking moves the score of c more wins.
d_k = p_k[c] - mean over valid donors of p_k^donor[c] (k = text, audio).

Part B (comparison sets, matched comparison sets). Swap winners (same rule) under 50-donor pools; flip rate = share of clip x gate pairs whose
winner differs from the full pool. Pools: global50 (random, seed 544, as in step 53), speaker50 (same speaker), nn50 (most similar,
as in step 53), emotion50 (donors whose gold emotion equals the clip's gold emotion), predemo50 (donors whose gold emotion equals the
clip's predicted class under the mean gate; needs no test label), spkemo50 (same speaker and same gold emotion). Matched pools need 50
such donors; clips without them fall back to global50 and are flagged; flip rates are reported on the included clips, next to the
global50 rate on the same clips.

Intervals: 1,000 dialogue bootstrap draws (common.dialogue_draws, seed 0); gates averaged inside each draw.
Usage:  python -I scripts/64_ablation_checks.py            (parts A and B)
        python -I scripts/64_ablation_checks.py --d-check  (part C, see the end of this file)
Output: results/ablation_checks.csv, results/ablation_checks_d.csv
"""
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_common as ac  # noqa: E402
from common import RESULTS, dialogue_draws  # noqa: E402

N_BOOT = importlib.import_module("06_analysis").N_BOOT
ALPHA = {"M1": 0.25, "M5": 0.5}
SEEDS = {"M1": list(range(10)), "M5": [0, 1, 2]}
K = ac.POOL_K
N_PERM = 20


def matched_masks(ok, fallback, keys_row, keys_don, seed):
    """Random k donors among valid donors with keys_don == keys_row[i]; rows without k fall back to `fallback` (flagged)."""
    rng = np.random.default_rng(seed)
    n = ok[0].shape[0]
    inc = np.ones(n, bool)
    mt, ma = torch.zeros_like(ok[0]), torch.zeros_like(ok[1])
    for i in range(n):
        for j, (m, valid) in enumerate(((mt, ok[0]), (ma, ok[1]))):
            cand = np.flatnonzero(valid[i].numpy())
            cand = cand[keys_don[cand] == keys_row[i]]
            if len(cand) < K:
                inc[i] = False
                m[i] = fallback[j][i]
                continue
            m[i, rng.choice(cand, K, replace=False)] = True
    return (mt, ma), inc


def model_pieces(tag):
    """Per gate: w (test), w (dev), pt, pa (test), mask-replacement fused probabilities, and the split function for pools."""
    if tag == "M1":
        B = ac.build_harness()
        th, ah = B["specs"]["M1 stronger audio"]
        ET, EA = B["ET"], B["EA"]
        y = B["y"]
        meta = B["D"]["meta"]
        gates = [ac.harness_gate(B, th, ah, s) for s in SEEDS[tag]]
        with torch.no_grad():
            pt, pa = torch.softmax(th(ET["test"]), 1), torch.softmax(ah(EA["test"]), 1)
            mT, mA = ET["clf"].mean(0, keepdim=True).expand_as(ET["test"]), EA["clf"].mean(0, keepdim=True).expand_as(EA["test"])
            pt_m, pa_m = torch.softmax(th(mT), 1), torch.softmax(ah(mA), 1)
            per = []
            for g in gates:
                w = g(ET["test"], EA["test"]).squeeze(1)
                wd = g(ET["dev"], EA["dev"]).squeeze(1)
                w_mt = g(mT, EA["test"]).squeeze(1)     # text masked
                w_ma = g(ET["test"], mA).squeeze(1)     # audio masked
                per.append(dict(w=w, w_dev=wd, mask_text=w_mt[:, None] * pt_m + (1 - w_mt[:, None]) * pa,
                                mask_audio=w_ma[:, None] * pt + (1 - w_ma[:, None]) * pa_m))
        split_fn = lambda g: ac.harness_split(B, th, ah, g, "test", ALPHA[tag])[3]
        emb, okd, lp = B["H"], B["ok"], B["lp"]
    else:
        M = ac.build_m5()
        y, meta, lp = M["y"], M["D"]["meta"], M["lp"]
        gates = [ac.m5_gate(M, s) for s in SEEDS[tag]]
        Z2, G, donor, ctx = M["Z2"], M["G"], M["donor"], M["ctxpart"]
        with torch.no_grad():
            pt, pa = torch.softmax(Z2["text"]["test"], 1), torch.softmax(Z2["audio"]["test"], 1)
            # masking: the clip's own-utterance logit part is replaced by the donor mean (the context part is kept)
            pt_m = torch.softmax(donor["text"].mean(0, keepdim=True) + ctx["text"]["test"], 1)
            pa_m = torch.softmax(donor["audio"].mean(0, keepdim=True) + ctx["audio"]["test"], 1)
            gT, gA = G["clf"][0].mean(0, keepdim=True).expand_as(G["test"][0]), G["clf"][1].mean(0, keepdim=True).expand_as(G["test"][1])
            per = []
            for g in gates:
                w = g(*G["test"]).squeeze(1)
                wd = g(*G["dev"]).squeeze(1)
                w_mt = g(gT, G["test"][1]).squeeze(1)
                w_ma = g(G["test"][0], gA).squeeze(1)
                per.append(dict(w=w, w_dev=wd, mask_text=w_mt[:, None] * pt_m + (1 - w_mt[:, None]) * pa,
                                mask_audio=w_ma[:, None] * pt + (1 - w_ma[:, None]) * pa_m))
        split_fn = lambda g: ac.m5_split(M, g, "test", ALPHA[tag])[3]
        emb, okd = M["G"], M["ok"]
    return dict(gates=gates, per=per, pt=pt, pa=pa, split_fn=split_fn, emb=emb, okd=okd, lp=lp, y=y, meta=meta)


def run(tag, rows):
    t0 = time.time()
    P = model_pieces(tag)
    gates, per, pt, pa, okd = P["gates"], P["per"], P["pt"], P["pa"], P["okd"]
    alpha, lp = ALPHA[tag], P["lp"]
    print(f"== {tag}: {len(gates)} gates trained ({time.time() - t0:.0f}s)", flush=True)

    full = [P["split_fn"](g) for g in gates]
    print(f"{tag} full pool done ({time.time() - t0:.0f}s)", flush=True)
    win = np.stack([o["e_cor_real"] > 0 for o in full])            # (G, n) text wins
    c = np.stack([o["c_cor"] for o in full])
    n = win.shape[1]
    idx = np.arange(n)

    # donor means for d (full pool)
    _, _, mt, ma, _, _ = ac.donor_pool_means(tag)
    ptn, pan = pt.numpy(), pa.numpy()
    E = {k: [] for k in ("gate", "shuf_gate", "const_text", "wd", "shuf_wd", "half_d", "fixed_d", "mask")}
    rng = np.random.default_rng(0)
    for gi, pg in enumerate(per):
        w = pg["w"].numpy()
        cc = c[gi]
        dt, da = np.abs(ptn[idx, cc] - mt[idx, cc]), np.abs(pan[idx, cc] - ma[idx, cc])
        E["gate"].append(w > 0.5)
        E["const_text"].append(np.ones(n, bool))
        E["wd"].append(w * dt > (1 - w) * da)
        E["half_d"].append(dt > da)
        m_ = float(pg["w_dev"].mean())
        E["fixed_d"].append(m_ * dt > (1 - m_) * da)
        perms = [rng.permutation(n) for _ in range(N_PERM)]
        E["shuf_gate"].append(np.mean([w[p] > 0.5 for p in perms], 0))
        E["shuf_wd"].append(np.mean([w[p] * dt > (1 - w[p]) * da for p in perms], 0))
        p0 = (pg["w"][:, None] * pt + (1 - pg["w"][:, None]) * pa)
        q0 = ac.qrule(p0, alpha, lp).numpy()[idx, cc]
        qt = ac.qrule(pg["mask_text"], alpha, lp).numpy()[idx, cc]
        qa = ac.qrule(pg["mask_audio"], alpha, lp).numpy()[idx, cc]
        E["mask"].append(np.abs(qt - q0) > np.abs(qa - q0))
        rows.append({"model": tag, "part": "info", "metric": f"fixed_weight_gate{gi}", "value": m_, "lo": np.nan, "hi": np.nan})
    A = {k: np.stack(v).astype(float) for k, v in E.items()}
    # agreement = E*win + (1-E)*(1-win) handles fractional (shuffled) explanations
    agree = {k: A[k] * win + (1 - A[k]) * (1 - win) for k in A}

    # reproduction of committed numbers
    from sklearn.metrics import f1_score
    f1 = np.mean([f1_score(P["y"]["test"].numpy(), c[g], average="weighted") for g in range(len(gates))])
    rows.append({"model": tag, "part": "repro", "metric": "weighted_f1_gate_corrected", "value": f1, "lo": np.nan, "hi": np.nan})
    rows.append({"model": tag, "part": "repro", "metric": "text_wins_share", "value": win.mean(), "lo": np.nan, "hi": np.nan})

    # ---- Part B pools
    meta = P["meta"]["test"]
    don_spk = ac.donor_speakers()
    y_clf, y_te = P["y"]["clf"].numpy(), P["y"]["test"].numpy()
    full_ok = okd["test"]
    masks, spk_inc = ac.build_pool_masks(full_ok, P["emb"]["test"], P["emb"]["clf"], meta["speaker"].values, don_spk,
                                         ("global50", "speaker50", "nn50"))
    g50 = masks["global50"]
    cmaj = np.array([np.bincount(c[:, i], minlength=7).argmax() for i in range(n)])
    masks["emotion50"], emo_inc = matched_masks(full_ok, g50, y_te, y_clf, 645)
    masks["predemo50"], pe_inc = matched_masks(full_ok, g50, cmaj, y_clf, 646)
    spkemo_row = np.array([f"{s}|{e}" for s, e in zip(meta["speaker"].values, y_te)])
    spkemo_don = np.array([f"{s}|{e}" for s, e in zip(don_spk, y_clf)])
    masks["spkemo50"], se_inc = matched_masks(full_ok, g50, spkemo_row, spkemo_don, 647)
    inc = {"global50": np.ones(n, bool), "nn50": np.ones(n, bool), "speaker50": spk_inc, "emotion50": emo_inc, "predemo50": pe_inc,
           "spkemo50": se_inc}
    pw = {}
    for pool, m in masks.items():
        okd["test"] = m
        pw[pool] = np.stack([P["split_fn"](g)["e_cor_real"] > 0 for g in gates])
        print(f"{tag} {pool}: included {inc[pool].mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    okd["test"] = full_ok
    for pool in masks:
        rows.append({"model": tag, "part": "pools", "metric": f"included_{pool}", "value": inc[pool].mean(), "lo": np.nan, "hi": np.nan})
        rows.append({"model": tag, "part": "pools", "metric": f"n_included_{pool}", "value": int(inc[pool].sum()), "lo": np.nan, "hi": np.nan})

    # agreement of the gate claim with each pool's winner (does a matched pool make the gate look better?)
    gclaim = A["gate"]

    def stat(ix):
        r = {}
        for k in agree:
            r[f"agree_{k}"] = agree[k][:, ix].mean()
        r["agree_wd_minus_shuf_wd"] = r["agree_wd"] - r["agree_shuf_wd"]
        r["agree_gate_minus_shuf_gate"] = r["agree_gate"] - r["agree_shuf_gate"]
        r["agree_wd_minus_half_d"] = r["agree_wd"] - r["agree_half_d"]
        r["agree_mask_minus_shuf_gate"] = r["agree_mask"] - r["agree_shuf_gate"]
        r["agree_mask_minus_gate"] = r["agree_mask"] - r["agree_gate"]
        for pool in masks:
            sel = ix[inc[pool][ix]]
            fl = (pw[pool][:, sel] != win[:, sel]).mean()
            base = (pw["global50"][:, sel] != win[:, sel]).mean()
            r[f"flip_{pool}"] = fl
            r[f"flip_global50_same_clips_{pool}"] = base
            r[f"excess_{pool}"] = fl - base
            r[f"gate_agree_{pool}"] = ((gclaim[:, sel] > 0.5) == pw[pool][:, sel]).mean()
        return r

    draws = dialogue_draws(meta["dialogue_id"].values, N_BOOT)
    p_ = stat(idx)
    bs = [stat(d) for d in draws]
    for k, v in p_.items():
        lo, hi = np.percentile([b[k] for b in bs], [2.5, 97.5])
        rows.append({"model": tag, "part": "B" if ("flip" in k or "excess" in k or "gate_agree_" in k) else "A", "metric": k,
                     "value": v, "lo": lo, "hi": hi})
    print(f"{tag} done ({time.time() - t0:.0f}s)", flush=True)


def main():
    rows = []
    for tag in ("M1", "M5"):
        run(tag, rows)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "ablation_checks.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__" and "--d-check" not in sys.argv:
    main()


# ---------------------------------------------------------------- Part C (added 2026-12-10 after Part B was read; post hoc)
# Why do emotion-matched pools flip more? Mean |d| (text, audio) at the corrected predicted class under each pool, first gate only.
def d_check():
    rows = []
    for tag in ("M1", "M5"):
        if tag == "M1":
            B = ac.build_harness()
            th, ah = B["specs"]["M1 stronger audio"]
            g = ac.harness_gate(B, th, ah, SEEDS[tag][0])
            out = ac.harness_split(B, th, ah, g, "test", ALPHA[tag])[3]
            okd, emb, y, meta = B["ok"], B["H"], B["y"], B["D"]["meta"]["test"]
        else:
            M = ac.build_m5()
            g = ac.m5_gate(M, SEEDS[tag][0])
            out = ac.m5_split(M, g, "test", ALPHA[tag])[3]
            okd, emb, y, meta = M["ok"], M["G"], M["y"], M["D"]["meta"]["test"]
        c = out["c_cor"]
        n = len(c)
        idx = np.arange(n)
        don_spk = ac.donor_speakers()
        y_clf, y_te = y["clf"].numpy(), y["test"].numpy()
        masks, _ = ac.build_pool_masks(okd["test"], emb["test"], emb["clf"], meta["speaker"].values, don_spk, ("global50", "speaker50", "nn50"))
        masks["emotion50"], _ = matched_masks(okd["test"], masks["global50"], y_te, y_clf, 645)
        masks["full"] = okd["test"]
        for pool in ("full", "global50", "nn50", "emotion50"):
            pt, pa, mt, ma, _, _ = ac.donor_pool_means(tag, ok=masks[pool])
            dt, da = np.abs(pt[idx, c] - mt[idx, c]), np.abs(pa[idx, c] - ma[idx, c])
            for k, v in (("mean_abs_d_text", dt.mean()), ("mean_abs_d_audio", da.mean()),
                         ("share_small_gap", (np.abs(dt - da) < 0.02).mean())):
                rows.append({"model": tag, "pool": pool, "metric": k, "value": v})
            print(tag, pool, f"|d_t| {dt.mean():.4f} |d_a| {da.mean():.4f} small gap {(np.abs(dt - da) < 0.02).mean():.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "ablation_checks_d.csv", index=False)


if __name__ == "__main__" and "--d-check" in sys.argv:
    d_check()
