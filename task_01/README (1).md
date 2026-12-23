# Task 1 Approach: Chess Elo Prediction

This document outlines the end-to-end pipeline for **Task 1**, covering exploratory data analysis, data cleaning, feature engineering, modeling, validation, and reproduction instructions.

---

## 1. EDA & Data Cleaning

- **Duplicate & Outlier Handling:** Removed duplicate `game_id` rows from `train.csv` and filtered extreme Elo outliers outside `[400, 3000]` (without dropping any rows from `test.csv`).
- **Provisional Ratings:** Flagged and down-weighted provisional `?` ratings (`is_provisional`, `sample_weight`) instead of discarding valid games.
- **Time Control Normalization:** Parsed `time_control` into `base_time`, `increment`, `tc_category`, and a `tc_is_exact` flag to distinguish parsed values (e.g., `600+5`) from label estimates (`rapid`, `classical`, `blitz`, `bullet`).
- **Game Result Reconstruction:** Reconstructed missing game results using trailing checkmate (`#`) markers in `moves_san`, leaving genuinely unknown results as `NaN`.
- **Game Length Verification:** Recomputed exact game length (`total_plies`) directly from `moves_uci`.

---

## 2. Feature Engineering

### Tactical & Positional SAN Features
- **Color-Split Tactical Counts:** Captures, checks, checkmates, promotions, kingside/queenside castling, castling ply timing, piece moves, and early-game activity.
- **Per-Move Ratios:** Normalized tactical counts relative to game length.

### Board-State Snapshots (`python-chess`)
- Extracted board-state snapshots at **plies 20, 40, and end of game**:
  - Material balance
  - Center control
  - Turn-aware legal-move mobility
  - King-safety flags

### Sequence & Opening Features
- **TF-IDF + Ridge:** `TfidfVectorizer` (1–3 move n-grams) paired with out-of-fold `Ridge` predictions.
- **Target Encoding:** Smoothed, fold-safe target encoding for the first **4, 6, and 8 plies**.
- **Opening Signatures:** Aligned categorical opening signatures (`opening_2ply`, `opening_4ply`, `opening_6ply`).

---

## 3. Modeling & Validation

- **Target Decomposition:** Modeled both average Elo and rating differential, then reconstructed individual player ratings:
  - `avg_elo = (white_elo + black_elo) / 2`
  - `elo_diff = white_elo - black_elo`
- **Model & Objective:** Trained **LightGBM** (`objective="regression_l1"`) to optimize **MAE** directly.
- **Validation Strategy:** Leak-free **5-Fold Cross-Validation** (`random_state=42`).
- **Submission Verification:** Confirmed `task1/submission.csv` contains:
  - **14,732 rows**
  - Exact columns: `id,elo`
  - Exact row order matching `sample_submission.csv`
  - Zero `NaN` or `inf` values

---

## 4. Results

| Metric | Score |
| :--- | :--- |
| **Combined 5-Fold OOF MAE** | `<fill in from notebook output>` |
| **Kaggle Leaderboard MAE** | `<fill in from Kaggle>` |

---

## 5. How to Reproduce

1. **Install dependencies:**
   ```bash
   pip install -r task1/requirements.txt
   ```
2. **Prepare data files:** Ensure `train.csv`, `test.csv`, and `sample_submission.csv` are available in the expected directory.
3. **Run the notebook:** Execute `task1/solution.ipynb` top-to-bottom (**Restart & Run All**).
