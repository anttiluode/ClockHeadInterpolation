# ClockHeadInterpolation

**Should a long-context fix spare a transformer's clock heads? No: sparing them is the worst choice.**

A rotary model read past its trained length usually has its positions squeezed back into range (position interpolation, PI). Squeezing slows the rotation, and [ClockToContent](https://github.com/anttiluode/ClockToContent) showed that a slowed rotation breaks the previous-token ("clock") heads, so I predicted that squeezing every head *except* the clock heads would beat squeezing all of them. It was the opposite. Predictions in [PREDICTIONS.md](PREDICTIONS.md), committed before the pilot and the run.

## Setup
EleutherAI/pythia-410m (trained context 2,048), CPU. 9 scientific-paper texts (SurpriseClock's corpus, duplicates removed), first 4,096 or 6,144 tokens, loss on the last 512. The clock family (30 of 384 heads) was found first: mean attention to the previous token above 0.2 on random tokens. Squeezing (positions × 2047/(T − 1)) was applied per head; everything else computes normally.

## Results (mean loss over 9 texts)

| Arm | T = 4,096 | T = 6,144 |
|---|---|---|
| raw (no squeezing) | 9.39 | 9.30 |
| PI (all heads squeezed) | **3.35** | **4.57** |
| PI except the 30 clock heads | 6.27 (+87% vs PI) | 6.59 (+44%) |
| PI except 30 random heads (3 draws, same layers) | 4.79 (+43%) | 5.97 (+31%) |
| PI only in the clock heads | 8.74 | 8.28 |
| short: last 2,048 tokens only, no squeezing | 2.45 | 2.68 |

Sparing the clock heads was worse than PI on all 9 texts at both lengths.

| Prediction | Outcome |
|---|---|
| 1. PI beats raw | held |
| 2. PI except clock beats PI by ≥ 1% (main) | **failed**: +87% / +44% worse, 0 of 9 texts |
| 3. PI except random within 0.5% of PI | **failed**: +43% / +31% worse |
| 4. PI clock-only within 5% of raw | **failed**: 7% / 11% better than raw |
| 5. short beats every other arm | held |

## Reading
- **Any head left at real positions damages the model.** Sparing 30 random heads costs 31–43%: a head that sees distances longer than any in training produces bad output, whatever its job.
- **Clock heads do the most damage.** Sparing them costs 1.4–2× more than sparing random heads. This fits ClockToContent: the clock heads write position into the stream as content, and many later heads read it, so position errors in the clock heads spread furthest. They are a bottleneck for position error as well as for position.
- **A slowed rotation hurts the clock heads less than unseen distances do.** In ClockToContent, a 2× slowdown (the same as squeezing to 4,096) broke induction on random tokens; here, on real text, the squeezed clock heads were still much better than unsqueezed ones.
- **The practical lesson:** a clock head can't be protected by leaving its rotation alone if it then sees distances it never saw. Protecting it would need a limited window (raw rotation but at most 2,048 tokens back), roughly what Self-Extend does for every head. Not tested here.
- As in SurpriseClock, simply dropping the far past beat every interpolation for this small model.

Limits: one small model with partial rotary (8 frequencies per head); a crude interpolation (plain PI); loss on 512 tokens of 9 texts.

## Run
`python clock_interp.py` (about 35 minutes on CPU; needs EleutherAI/pythia-410m in the local Hugging Face cache and the SurpriseClock texts).

MIT License.
