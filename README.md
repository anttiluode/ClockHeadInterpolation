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

## Part 2: windowed clock heads (28 Dec 2026)

**Give the clock heads back their real rotation, but let them look back at most 2,048 tokens, and PI stops hurting.**
Predictions in [PREDICTIONS2.md](PREDICTIONS2.md), committed before any run. `python clock_window.py` (GPU, float32,
about 5 minutes). Same model, texts, clock family and random sets as part 1. A custom attention function applies the
per-head window; with no window it matches the library's attention exactly (relative difference 0.0), and the PI
arm reproduces part 1 (3.351, 4.565).

| Arm (mean loss, 9 texts) | T = 4,096 | T = 6,144 |
|---|---|---|
| PI (all heads squeezed) | 3.35 | 4.57 |
| **clockwin**: clock heads real positions + window 2,048, rest PI | **2.48 (−26%, 9/9 texts)** | **2.83 (−38%, 9/9)** |
| randwin: 30 random heads treated the same (3 draws) | 3.54 (+6%) | 4.76 (+4%) |
| clockwin_sink: as clockwin, token 0 also visible | 3.21 | 3.60 |
| clockwin64: window 64 | 2.51 | 2.84 |
| swa_all: every head real positions + window 2,048, no PI | 4.15 | 4.52 |
| short: last 2,048 tokens only | 2.45 | 2.68 |

| Prediction | Outcome |
|---|---|
| 1. clockwin beats PI by ≥ 1% at both lengths, ≥ 7/9 texts (main) | **held**: −26% / −38%, 9/9 at both |
| 2. clockwin beats the randwin mean by ≥ 1% | **held**: −30% / −41%, 9/9 texts against every draw |
| 3. short beats every arm | held, narrowly over clockwin (1% / 5%); clockwin beats short on 3 of 9 texts at 4,096 |

Exploratory, run after seeing the results (`results_window_explore.json`): clock heads squeezed **and** windowed
give 3.38 / 4.59, no better than PI. Window 8 gives 2.56 / 2.89.

Reading:
- **Both halves are needed.** Real rotation without a window: 6.27 (part 1). Window without real rotation: 3.38,
  same as PI. Real rotation inside a window: 2.48. The clock heads need their true local angles, and they can only
  have them if they never see a distance outside training. This supports part 1's after-the-fact explanation.
- **The clock heads only need a few tokens.** Windows of 2,048, 64 and 8 give 2.48, 2.51 and 2.56.
- **Keeping token 0 visible hurts** (2.48 → 3.21): an attention sink at an unseen distance is itself an unseen
  distance. The windowed clock heads don't need a sink.
- **It is specific to clock heads.** The same treatment on 30 layer-matched random heads makes things worse than PI.
- **What it does not show.** Windowed clock heads remove most of PI's damage, but they don't yet make the extra
  context useful: dropping the far past (short) is still about as good on average. One small model (410m, partial
  rotary), plain PI, 9 texts. Whether it improves YaRN or NTK scaling, or helps a model that does use long context,
  is untested.
