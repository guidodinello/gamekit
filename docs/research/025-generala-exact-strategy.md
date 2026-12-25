# 025 — Generala: exact optimal strategy, and how few rules get close to it

**Status:** idea
**Last touched:** 2026-12-25

## Hypothesis

Generala is mostly luck, and one small table of "what each box is worth"
plus the basic dice probabilities plays close to the optimal strategy.

## Questions to answer

1. **Solo optimum.** What is the maximum expected score, and what does the
   optimal player do? (First pass below.)
2. **Few rules.** How much of the gap between a naive player and the optimum
   does a strategy a person can memorize recover? The solver's dice choices
   still need turning into rules of thumb for which dice to keep.
3. **What to cross out** ("tachar"), and when, once a turn goes badly.
4. **Playing to win, not for points.** Against an opponent, how should play
   change when behind or ahead near the end? Maximizing mean score and
   maximizing win probability are different goals.

## Why we believe it

- The close relative Yahtzee is solved exactly for solo play by dynamic
  programming, averaging 254.59 points —
  [Yahtzee: Reinforcement Learning Techniques for Stochastic Combinatorial
  Games](https://arxiv.org/abs/2601.00007) (citing Verhoeff 1999) —
  takeaway: no training is needed for solo play; the same paper calls
  multiplayer intractable to solve exactly. Read from a search summary only.
- Generala is smaller: with no upper-section bonus, solo state is just the
  set of open boxes (plus one flag for doble generala) — no external source;
  first pass below.

## First pass (exploratory, 2026-12-25)

Exact dynamic programming over every set of open boxes. A throwaway script,
not committed; it solves the 10-box game in under a second.

Rules assumed: 10 boxes, 3 rolls; 1–6 score the sum of that face; escalera
20 (12345 or 23456), full 30, póker 40, generala 50; +5 for a served
escalera, full or póker. Five of a kind counts as póker but not as full.
A served generala scores 50 instead of winning the game outright.

| Strategy | Expected score |
|---|---|
| Greedy: maximize this turn's points | 141.0 |
| One table: maximize this turn's points minus the box's value (below) | 148.2 |
| Optimal | 149.1 |

The table recovers about 89% of the gap between greedy and optimal. A direct
dice simulation (3,000 games each) agrees with the solver: greedy
140.2 ± 1.1, table 148.5 ± 1.1 (95% CI).

**The table** — how much expected score is lost by not having the box at the
start of the game:

| 1 | 2 | 3 | 4 | 5 | 6 | escalera | full | póker | generala |
|---|---|---|---|---|---|---|---|---|---|
| 9.1 | 11.0 | 13.3 | 15.7 | 18.3 | 20.9 | 15.2 | 29.5 | 35.9 | 14.7 |

Reading it: a score above the box's number is a good use of that box, and
when crossing one out, the lowest number is the cheapest. At the start that
is the 1s, before generala.

**Chance of making a box in one turn when aiming only for it:** full 36.3%,
póker 29.1%, escalera 26.1%, generala 4.6%.

**Luck.** One game's score has a standard deviation of about 31 points. By a
normal approximation, that makes optimal beat greedy only about 57% of the
time head to head, and beat the table about 51%. Skill is real but small in a
single game.

Adding doble generala (100 points, only after scoring generala) raises the
optimum to 159.6.

## Rules to fix first

House rules differ
([Wikipedia](https://en.wikipedia.org/wiki/Generala)), so make these engine
parameters:

- whether doble generala is played, and its value;
- whether a served generala wins outright (1 in 1,296 per first roll);
- which straights count (some tables also allow 1-3-4-5-6);
- whether five of a kind can be scored as full;
- whether boxes can be filled in any order.

## How to test

- **Metric:** exact expected score for solo; win rate with a Wilson interval
  for two players (see [005](005-eval-statistics.md)).
- **Design:** use the exact solver as the reference, and score every
  human-playable rule set by its gap to it. Then two players: optimal-for-score
  against a variant that takes more risk when behind, rotating who starts.
- **Gate:** not set. Suggested: a rule set that fits on one card and stays
  within 2 points of the optimum.
- **Cost estimate:** low. Needs a small consumer repo with the rules and the
  solver; no training for solo.

## Result

No pre-registered run yet; only the exploratory numbers above.

## Related notes

- [005 — Eval statistics: Wilson intervals and eval-in-loop](005-eval-statistics.md)
- [014 — Per-hand win-rate ceiling vs match-play compounding](014-per-hand-vs-match-win-rate.md)
- [018 — Human baseline as a sanity check](018-human-baseline-sanity-check.md)
- [024 — Conga / Chinchón](024-conga-cut-and-meld-switch.md)
