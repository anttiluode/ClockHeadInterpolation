# Clock-head interpolation: which heads should have their positions squeezed?

Written 26 December 2026, before any run.

## Idea
A rotary model read past its trained length usually needs its positions squeezed back into the trained range (position interpolation, PI). Squeezing positions by a factor is the same as slowing the rotation by that factor. ClockToContent found that slowing the rotation by 2× broke Qwen3-1.7B's previous-token ("clock") heads, and only those heads; the heads downstream were immune. So squeezing should help the many heads that read long-range content but hurt the few clock heads that need fine local timing. Prediction: **squeeze every head except the clock heads**. This is YaRN's idea (leave fast rotary frequencies alone, interpolate slow ones) applied per head instead of per frequency.

Earlier today I suggested the opposite ("interpolate only the clock heads"). Thinking it through against ClockToContent, I now expect that to do little; it is kept as an arm.

## Setup
- EleutherAI/pythia-410m (trained context 2,048; 24 layers × 16 heads, no key sharing; rotary on 25% of each head, base 10,000). CPU, float32.
- Texts: the scientific-paper texts in SurpriseClock/data, sorted by name, first 10, exact duplicates removed (9 texts). First T tokens, T ∈ {4096, 6144}. Score: mean loss on the final 512 tokens (as in SurpriseClock).
- Clock family, found before any scoring: heads whose mean attention to offset 1 is above 0.2 on 8 sequences of 100 random tokens (ids 1000–30000, seed 0), queries 10–99, normal positions.
- Squeezing = position ids × 2047/(T − 1) in the chosen heads; other heads keep their real positions 0..T−1. Every head computes normally otherwise.

## Arms
- **raw**: real positions everywhere.
- **PI**: squeezed everywhere.
- **PI_except_clock**: squeezed everywhere except the clock family.
- **PI_clock_only**: squeezed only in the clock family.
- **PI_except_random** (3 draws): squeezed everywhere except a random set of non-clock heads, one per clock head and in the same layer where possible.
- **short**: only the last 2,048 tokens, normal positions (SurpriseClock's winner).

## Predictions (mean loss over the 9 texts, at each length)
1. PI beats raw.
2. **Main:** PI_except_clock beats PI by at least 1% of PI's loss, at both lengths, and on at least 7 of 9 texts.
3. PI_except_random is within 0.5% of PI on average (the gain is specific to clock heads).
4. PI_clock_only stays within 5% of raw: squeezing only the clock heads doesn't rescue long context.
5. short still beats every other arm (SurpriseClock found the extra past isn't used well).
If 2 fails while 3 holds, clock heads don't need protecting here; if 2 and 3 both pass by similar amounts, protecting any heads helps and the effect isn't about clocks.

## Pilot (1 text, T = 4096), before the full run; nothing changed afterwards
Clock family: 30 heads. Loss: raw 9.49, PI 2.67, PI_except_clock **6.17**, PI_clock_only 8.82, PI_except_random 3.74–4.24, short 1.63. The main prediction (2) failed badly in the pilot: sparing the clock heads is much worse than squeezing everything, and worse than sparing random heads. The full run goes ahead as written.
