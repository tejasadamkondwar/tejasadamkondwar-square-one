Task 1 Approach
EDA & Data Cleaning
Removed duplicate game_id rows from train.csv and filtered extreme Elo outliers outside [400, 3000] (without dropping any test.csv rows).
Flagged and down-weighted provisional ? ratings (is_provisional, sample_weight) instead of discarding valid games.
Normalized time_control into base_time, increment, tc_category, and a tc_is_exact flag to distinguish parsed values (600+5) from label estimates (rapid, classical, blitz, bullet).
Reconstructed missing game results via trailing checkmate (#) markers in moves_san, leaving genuinely unknown results as NaN.
Recomputed exact game length (total_plies) directly from moves_uci.
Feature Engineering
Color-split SAN tactical counts (captures, checks, checkmates, promotions, kingside/queenside castling, castling ply timing, piece moves, early-game activity) and per-move ratios.
python-chess board-state snapshots at plies 20, 40, and end of game (material balance, center control, turn-aware legal-move mobility, and king-safety flags).
Sequence and opening features: TfidfVectorizer (1–3 move n-grams) + out-of-fold Ridge predictions, smoothed fold-safe target encoding for the first 4/6/8 plies, and aligned categorical opening signatures (opening_2ply, opening_4ply, opening_6ply).
Modeling & Validation
Modeled avg_elo = (white_elo + black_elo) / 2 and elo_diff = white_elo - black_elo, then reconstructed white_elo and black_elo.
Trained LightGBM (objective="regression_l1") using leak-free 5-Fold Cross-Validation (random_state=42) to optimize MAE directly.
Verified task1/submission.csv has 14,732 rows, id,elo columns, exact sample_submission.csv row order, and zero NaN/inf values.
Results
Combined 5-Fold OOF MAE: <fill in from notebook output>
Kaggle Leaderboard MAE: <fill in from Kaggle>
How to Reproduce
Install dependencies from task1/requirements.txt.
Run task1/solution.ipynb top-to-bottom (Restart & Run All) with train.csv, test.csv, and sample_submission.csv available.
