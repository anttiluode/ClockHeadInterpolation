"""Part 2: windowed clock heads under PI. Predictions in PREDICTIONS2.md (written first).
python clock_window.py [--check] -> results_window.json
"""
import glob, hashlib, json, sys, time
import numpy as np
import torch
import transformers.models.gpt_neox.modeling_gpt_neox as g
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, TRAIN, SCORE, CH = "EleutherAI/pythia-410m", 2048, 512, 512
DATA = "D:/anttiluode/SurpriseClock/data"
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
P1 = json.load(open("results.json"))
FAM = {tuple(x) for x in P1["clock_family"]}
RAND = [{tuple(x) for x in r} for r in P1["random_sets"]]

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32,
                                         attn_implementation="eager").eval().cuda()
NL, NH = m.config.num_hidden_layers, m.config.num_attention_heads
ALL = {(l, h) for l in range(NL) for h in range(NH)}
rot = m.gpt_neox.rotary_emb
ORIG_ROPE, ORIG_ATTN = g.apply_rotary_pos_emb, g.eager_attention_forward
S = {"layer": None, "pi": set(), "pi_cs": None, "win": set(), "W": None, "sink": False, "custom": True}


def rope(q, k, cos, sin, *a, **kw):
    qn, kn = ORIG_ROPE(q, k, cos, sin, *a, **kw)
    hs = [h for (l, h) in S["pi"] if l == S["layer"]]
    if hs:
        qp, kp = ORIG_ROPE(q, k, S["pi_cs"][0], S["pi_cs"][1], *a, **kw)
        idx = torch.tensor(hs, device=q.device)
        qn[:, idx] = qp[:, idx]; kn[:, idx] = kp[:, idx]
    return qn, kn


def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    if not S["custom"]:
        return ORIG_ATTN(module, query, key, value, attention_mask, scaling, dropout, **kw)
    assert query.shape[0] == 1
    H, T = query.shape[1], query.shape[2]
    wh = torch.zeros(H, dtype=torch.bool, device=query.device)
    for (l, h) in S["win"]:
        if l == module.layer_idx:
            wh[h] = True
    out = torch.empty_like(query)
    for a in range(0, T, CH):
        b = min(T, a + CH)
        sc = torch.matmul(query[:, :, a:b], key[:, :, :b].transpose(2, 3)) * scaling      # (1,H,q,k)
        i = torch.arange(a, b, device=query.device)[:, None]
        j = torch.arange(b, device=query.device)[None]
        ok = (j <= i)[None].expand(H, -1, -1).clone()
        if wh.any():
            inwin = (j > i - S["W"])
            if S["sink"]:
                inwin = inwin | (j == 0)
            ok[wh] &= inwin
        sc = sc.masked_fill(~ok[None], float("-inf"))
        out[:, :, a:b] = torch.matmul(sc.softmax(-1), value[:, :, :b])
    return out.transpose(1, 2).contiguous(), None


g.apply_rotary_pos_emb = rope
g.eager_attention_forward = attn
for i, layer in enumerate(m.gpt_neox.layers):
    layer.attention.register_forward_pre_hook(lambda mod, args, i=i: S.__setitem__("layer", i))


def loss(ids, pi=frozenset(), win=frozenset(), W=None, sink=False):
    T = len(ids)
    S.update(pi=set(pi), win=set(win), W=W, sink=sink)
    if pi:
        pos = (torch.arange(T, dtype=torch.float32, device="cuda") * (TRAIN - 1) / (T - 1))[None]
        S["pi_cs"] = rot(torch.zeros(1, device="cuda"), pos)
    lg = m(ids[None].cuda()).logits[0, -SCORE - 1:-1].float()
    S.update(pi=set(), win=set())
    return float(-lg.log_softmax(-1).gather(-1, ids[-SCORE:, None].cuda()).mean())


def docs():
    out, seen = [], set()
    for p in sorted(glob.glob(DATA + "/*.txt"))[:10]:
        hsh = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if hsh in seen: continue
        seen.add(hsh); out.append(p)
    return out


def check():
    ids = torch.tensor(tok.encode(open(docs()[0], encoding="utf-8").read())[:600]).cuda()[None]
    S["custom"] = False; a = m(ids).logits
    S["custom"] = True; b = m(ids).logits
    rel = float((a - b).abs().max() / a.abs().max())
    print("self-check custom vs library eager, max rel logit diff", rel, flush=True)
    assert rel <= 1e-4
    return rel


def main():
    rel = check()
    if "--check" in sys.argv:
        return
    arms = {"PI": dict(pi=ALL),
            "clockwin": dict(pi=ALL - FAM, win=FAM, W=TRAIN),
            **{f"randwin_{d}": dict(pi=ALL - r, win=r, W=TRAIN) for d, r in enumerate(RAND)},
            "clockwin_sink": dict(pi=ALL - FAM, win=FAM, W=TRAIN, sink=True),
            "clockwin64": dict(pi=ALL - FAM, win=FAM, W=64),
            "swa_all": dict(win=ALL, W=TRAIN)}
    ds = docs()
    assert [p.split("/")[-1].split("\\")[-1] for p in ds] == P1["texts"]
    res = {"self_check_rel": rel, "texts": P1["texts"], "runs": {}}
    t0 = time.time()
    for T in (4096, 6144):
        rows = []
        for p in ds:
            ids = torch.tensor(tok.encode(open(p, encoding="utf-8").read()))[:T]
            assert len(ids) == T
            r = {k: loss(ids, **v) for k, v in arms.items()}
            r["short"] = loss(ids[-TRAIN:])
            rows.append(r)
            print(T, p.split("\\")[-1][:28], {k: round(v, 3) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        mean["randwin_mean"] = float(np.mean([mean[f"randwin_{d}"] for d in range(3)]))
        pct = lambda a, b: 100 * (mean[a] - mean[b]) / mean[b]
        res["runs"][str(T)] = dict(
            mean_loss=mean, clockwin_vs_PI_pct=pct("clockwin", "PI"), clockwin_vs_randwin_pct=pct("clockwin", "randwin_mean"),
            texts_clockwin_beats_PI=int(sum(r["clockwin"] < r["PI"] for r in rows)),
            part1_PI_mean=P1["runs"][str(T)]["mean_loss"]["PI"], per_text=rows)
        print(json.dumps({k: v for k, v in res["runs"][str(T)].items() if k != "per_text"}, indent=1), flush=True)
    json.dump(res, open("results_window.json", "w"), indent=1)


if __name__ == "__main__":
    main()
