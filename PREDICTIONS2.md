# Part 2: windowed clock heads

Written 28 December 2026, before any run of part 2. Claude (1101 session), at Antti's request.

## Idea
Part 1: under position interpolation (PI), leaving the 30 clock heads at real positions was the worst choice
(+87% loss at 4,096 tokens), worse than sparing 30 random heads (+43%). The after-the-fact reading (README, and
ClockToContentPaper section 4.5): an unsqueezed clock head sees query-key distances longer than any in training,
and clock heads are the heads most sensitive to angle. If that reading is right, the fix is to keep the clock
heads' true rotation but limit how far back they can look, so they never meet an unseen distance. Clock heads
only need the last few tokens. All other heads keep PI as in part 1.

## Setup (as part 1 unless stated)
- EleutherAI/pythia-410m, the same 9 texts, T in {4096, 6144}, mean loss on the last 512 tokens.
- Clock family and the 3 random sets: exactly those saved in part 1's results.json (30 heads each).
- GPU, float32, TF32 off. Attention computed by my own eager function in query chunks, so that a per-head key
  window can be applied. Self-check before scoring: with no window, it matches the library's eager attention on
  a 512-token text (max relative logit difference <= 1e-4). PI and short are recomputed here, and the comparison
  uses only numbers from this run.
- Window W: a windowed head at query t sees keys t-W+1 .. t only, so its largest distance is W-1.

## Arms
- **PI**: all heads squeezed (reference).
- **short**: last 2,048 tokens, normal positions (reference).
- **clockwin** (main): clock family at real positions with window 2,048; everything else PI.
- **randwin** (3 draws): the 3 random sets of part 1 at real positions with window 2,048; everything else PI.
- **clockwin_sink**: as clockwin, but token 0 also stays visible to the windowed heads (attention-sink control,
  StreamingLLM), at its real distance.
- **clockwin64**: as clockwin with window 64.
- **swa_all**: every head at real positions with window 2,048 (plain sliding-window attention, no PI).

## Predictions (mean loss over the 9 texts)
1. **Main:** clockwin beats PI by at least 1% of PI's loss, at both lengths, and on at least 7 of 9 texts at 4,096.
2. **Specificity:** clockwin beats the mean of the three randwin arms by at least 1% at both lengths.
3. short still beats every other arm (as in part 1 and SurpriseClock).
4. Descriptive, no prediction: clockwin_sink vs clockwin, clockwin64 vs clockwin, swa_all.

If 1 fails, the explanation in part 1 and in the paper's 4.5 (unseen distances) is not supported as a usable
fix and must be marked so there. If 1 holds and 2 fails, windowing helps whichever heads it is applied to,
and the effect is not about clock heads.
