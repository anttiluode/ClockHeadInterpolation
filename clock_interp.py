"""Clock-head interpolation on pythia-410m. Predictions in PREDICTIONS.md (written first).
python clock_interp.py [--pilot] -> results.json
"""
import glob, hashlib, json, sys, time
import numpy as np
import torch
import transformers.models.gpt_neox.modeling_gpt_neox as g
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, TRAIN, SCORE = "EleutherAI/pythia-410m", 2048, 512
DATA = "D:/anttiluode/SurpriseClock/data"
torch.set_grad_enabled(False)


def clock_family():
    e = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32,
                                             attn_implementation="eager").eval()
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.integers(1000, 30000, size=(8, 100)))
    A = torch.stack(e(x, output_attentions=True).attentions, 1)        # (B, L, H, T, T)
    q = torch.arange(10, 100)
    off1 = A[..., q, q - 1].mean((0, -1))
    fam = sorted((l, h) for l in range(off1.shape[0]) for h in range(off1.shape[1]) if off1[l, h] > 0.2)
    del e, A
    return fam, off1.shape[0], off1.shape[1]


FAM, NL, NH = clock_family()
print("clock family", len(FAM), FAM, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32).eval()
rot = m.gpt_neox.rotary_emb
ORIG = g.apply_rotary_pos_emb
S = {"layer": None, "heads": set(), "pi": None}


def wrapped(q, k, cos, sin, *a, **kw):
    qn, kn = ORIG(q, k, cos, sin, *a, **kw)
    hs = [h for (l, h) in S["heads"] if l == S["layer"]]
    if hs:
        qp, kp = ORIG(q, k, S["pi"][0], S["pi"][1], *a, **kw)
        idx = torch.tensor(hs)
        qn[:, idx] = qp[:, idx]; kn[:, idx] = kp[:, idx]
    return qn, kn


g.apply_rotary_pos_emb = wrapped
for i, layer in enumerate(m.gpt_neox.layers):
    layer.attention.register_forward_pre_hook(lambda mod, args, i=i: S.__setitem__("layer", i))


def loss(ids, heads):
    T = len(ids)
    S["heads"] = heads
    if heads:
        S["pi"] = rot(torch.zeros(1), (torch.arange(T, dtype=torch.float32) * (TRAIN - 1) / (T - 1))[None])
    lg = m(ids[None]).logits[0, -SCORE - 1:-1]
    S["heads"] = set()
    return float(-lg.log_softmax(-1).gather(-1, ids[-SCORE:, None]).mean())


def main():
    pilot = "--pilot" in sys.argv
    allh = {(l, h) for l in range(NL) for h in range(NH)}
    fam = set(FAM)
    rng = np.random.default_rng(1)
    rand = []
    for d in range(3):
        pick = set()
        for l, _ in FAM:
            pool = [h for h in range(NH) if (l, h) not in fam and (l, h) not in pick]
            pick.add((l, int(rng.choice(pool))))
        rand.append(pick)
    arms = {"raw": set(), "PI": allh, "PI_except_clock": allh - fam, "PI_clock_only": fam,
            **{f"PI_except_random_{d}": allh - r for d, r in enumerate(rand)}}
    docs, seen = [], set()
    for p in sorted(glob.glob(DATA + "/*.txt"))[:10]:
        hsh = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if hsh in seen: continue
        seen.add(hsh); docs.append(p)
    if pilot: docs = docs[:1]
    lengths = [4096] if pilot else [4096, 6144]
    res = {"clock_family": FAM, "random_sets": [sorted(r) for r in rand], "texts": [p.split("/")[-1].split("\\")[-1] for p in docs], "runs": {}}
    t0 = time.time()
    for T in lengths:
        rows = []
        for p in docs:
            ids = torch.tensor(tok.encode(open(p, encoding="utf-8").read()))
            assert len(ids) >= T, (p, len(ids))
            ids = ids[:T]
            r = {k: loss(ids, h) for k, h in arms.items()}
            r["short"] = loss(ids[-TRAIN:], set())
            rows.append(r)
            print(T, p.split("\\")[-1][:30], {k: round(v, 3) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
        keys = rows[0].keys()
        mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        mean["PI_except_random_mean"] = float(np.mean([mean[f"PI_except_random_{d}"] for d in range(3)]))
        summ = {"mean_loss": mean,
                "except_clock_vs_PI_pct": 100 * (mean["PI_except_clock"] - mean["PI"]) / mean["PI"],
                "except_random_vs_PI_pct": 100 * (mean["PI_except_random_mean"] - mean["PI"]) / mean["PI"],
                "clock_only_vs_raw_pct": 100 * (mean["PI_clock_only"] - mean["raw"]) / mean["raw"],
                "texts_except_clock_beats_PI": int(sum(r["PI_except_clock"] < r["PI"] for r in rows)),
                "per_text": rows}
        res["runs"][str(T)] = summ
        print(json.dumps({k: v for k, v in summ.items() if k != "per_text"}, indent=1), flush=True)
    if not pilot:
        json.dump(res, open("results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
