# 024 — Conga / Chinchón: average points per hand, when to cut, when to switch melds

**Status:** idea
**Last touched:** 2026-12-24

## Hypothesis

In conga/chinchón, simple rules computed by simulation — a cut threshold that
depends on the turn and the match score, and a rule for when to abandon the
melds being built for others — score fewer points per hand than the naive
policy "cut as soon as it is legal, never change plan".

## Questions to answer

1. **Average points per hand.** What is the distribution (not just the mean)
   of the points a player is left with at the end of a hand, by policy,
   number of players and seat? This is the baseline for the other two.
2. **When to cut.** Given the unmatched points in hand, the turn and the
   score: cut now, or keep drawing to lower the count, go for the -10 of a
   fully melded hand, or go for chinchón?
3. **When to switch melds** ("cambiar de juego"). Given a partial plan (which
   sets/runs are being built) and the cards already seen, when is it worth
   breaking it for another? Counting live outs is the natural first rule.
4. **Which partial melds are worth keeping.** Example: holding two 12s, is it
   worth waiting for a third, or better to discard them early in case someone
   cuts? The trade-off is the chance of completing the meld before the hand
   ends against the points left in hand if it ends first. Without jokers, a
   pair has 2 outs, the same as two consecutive same-suit cards open at both
   ends, but a pair of 12s risks 20 points (with face cards at 10) and a pair
   of 2s only 4. So the answer should depend on card value, live outs, turn,
   and whether a card also fits another meld. Target output: a table of
   keep/discard by partial meld and turn.
5. **Et cetera** (not in the original idea, added while writing this up):
   take the discard or draw blind; which card is safest to discard; how much
   a joker is worth; how play changes near elimination.

## Why we believe it

- The cut decision has been studied in gin rummy, a close relative —
  [Knocking in the Game of Gin
  Rummy](https://doi.org/10.1609/AAAI.V35I17.17837) (AAAI 2021) — takeaway:
  simulating discard x knock policies and then regressing on the best
  player's knock decisions is a workable method. Read from a search summary
  only, not the full paper.
- Turn number and an estimate of the opponent's hand are useful inputs —
  [Modeling Expert Knowledge in a Heuristic-Based Gin Rummy
  Agent](https://cdn.aaai.org/ojs/17834/17834-13-21328-1-2-20210518.pdf)
  (AAAI 2021) — takeaway: a fixed threshold is probably too simple. Same
  caveat: search summary only.
- Gin rummy's numbers should not transfer directly: conga has 7 cards, a
  Spanish deck, and scores the points left in hand towards elimination —
  no external source; reasoning, not yet tested.

## Rules to fix first

The answers depend on the house rules, and sources disagree on them
([Wikipedia](https://en.wikipedia.org/wiki/Chinch%C3%B3n_(card_game))).
Make these parameters of the engine and pick a default before running:

- deck (40, 48 or 50 cards) and number of jokers;
- card values (face cards all 10, or 10/11/12);
- maximum unmatched points allowed to cut;
- bonus for a fully melded hand (commonly -10) and value of chinchón, with
  and without a joker;
- whether other players may lay off cards on the cutter's melds;
- match limit (commonly 100) and re-entry ("reenganche").

## How to test

- **Metric:** mean points per hand with a confidence interval, plus the full
  distribution; then match win rate, because minimizing points per hand and
  winning the match may differ (see
  [014](014-per-hand-vs-match-win-rate.md)).
- **Design:** start with 2 players. Sweep a fixed cut threshold, then let it
  vary by turn, then by score; add meld switching as a separate arm so the
  two effects are not mixed. For question 4, start from the same hand and
  compare keeping the pair against discarding it, by rank and turn. Rotate seats and share deals across arms
  (`gamekit.seats`, `gamekit.mc`, `gamekit.benchmark`).
- **Gate:** not set. Choose the smallest difference worth detecting once
  question 1 gives the variance, and size `n` from that.
- **Cost estimate:** needs a new consumer repo with a conga engine, including
  an exact best-meld solver (7 cards, so brute force should do). No training
  is needed for the first pass.

## Result

Not started; no engine exists yet.

## Related notes

- [005 — Eval statistics: Wilson intervals and eval-in-loop](005-eval-statistics.md)
- [014 — Per-hand win-rate ceiling vs match-play compounding](014-per-hand-vs-match-win-rate.md)
- [016 — Positional (mano) advantage must be rotated out of a benchmark arm](016-positional-advantage-rotation.md)
- [018 — Human baseline as a sanity check](018-human-baseline-sanity-check.md)
