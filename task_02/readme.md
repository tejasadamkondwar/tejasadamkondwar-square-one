# Task 2: Chess Bot Tournament

## Approach Summary

* **Interface:** Implements `get_move(fen: str) -> str` returning one legal move in lowercase UCI format (`e2e4`, `e7e8q`, `e1g1`, `e5d6`).
* **Search Algorithm:**
  * **Principal Variation Search (PVS / NegaScout)** with **Iterative Deepening** (depths 1–12) and a strict **0.84 s/move** safety deadline (0.16 s buffer below the 1.0 s hard limit).
  * **Aspiration Windows** around the previous iteration's score (widening on fail-low/fail-high).
  * **Null Move Pruning**, **Reverse Futility Pruning** (`depth <= 2`), **Futility Pruning** (`depth == 1`), **Check Extensions** (capped), and **History-Adjusted Late Move Reductions (LMR)**.
  * **Quiescence Search** (up to 6 plies of captures/promotions) with **Delta Pruning** and a fast **Static Exchange Evaluation (SEE)** check to skip clearly losing captures.
  * **Active-path repetition check** (`board.is_repetition(2)`) to avoid throwing away winning positions via threefold repetition.
* **Move Ordering:**
  * Single-pass scoring: PV move first, promotions, winning/equal captures (MVV-LVA), **Killer Moves** (ply-indexed), **Countermove Heuristic** (indexed by previous move), losing captures, and capped **History Heuristic** (`64×64` from/to squares).
* **Evaluation Function:**
  * **PeSTO-style Tapered Evaluation** smoothly blending separate middlegame and endgame material + Piece-Square Tables by game phase.
  * **Fast Bitboard Mobility** (`attacks_mask` popcounts for Knights, Bishops, Rooks, Queens).
  * **Pawn Structure & Piece Activity:** passed pawn bonus (MG/EG), isolated pawn penalty, doubled pawn penalty, bishop pair bonus, rook on open/semi-open file, and rook on 7th rank (2nd for Black).
  * **King Safety:** middlegame king attack zone penalty weighted by attacking piece type.

## Rules Compliance

* Uses **only** `python-chess` and Python stdlib (`time`, `random`, `pathlib`).
* **No** external chess engines, opening books, endgame tablebases, position-keyed lookup/transposition tables, `pickle` files, subprocesses, or network access.
* Before final submission, rename `bot(4).py` to `bot.py` inside `task2/` (and keep `task2/` under 50 MB).

## Verified Benchmarks (`bot(4).py`)

* **Import time:** `0.0085 s` (limit: `20 s`)
* **Max edge-case move time:** `0.850 s` (limit: `1.0 s`), **0 faults**
* **Tactics:** Mate-in-1 `d1d8` (`0.001 s`), Mate-in-2 `e2e8` (`0.001 s`), immediate promotion `e7e8q`
* **4-game Head-to-Head vs. `bot(3).py`:** 0 losses, 1 draw (`1/2-1/2` at ply 39), 3 near-equal at ply 62 (`-1, 0, -2, 0` material), **0 faults**

## Training Data & Source

* None — classic heuristic search-based bot with no trained model weights or external dataset.

## External Code & References

* Built on the starter `bot.py` interface provided by IITG.ai Square One.
* Middlegame/endgame Piece-Square Tables adapted from classic PeSTO / Tomasz Michniewski evaluation tables.

## Local Quick Check

```bash
python bot.py
```