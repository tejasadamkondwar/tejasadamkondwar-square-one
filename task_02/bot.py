"""
IITG.AI | Square One | Task 2: Chess Bot — Iteration 4: bot(4).py

Improvements over bot(3).py:
    1. Lightweight Static Exchange Evaluation (SEE) heuristic for capture ordering
       and pruning obviously losing captures in Quiescence Search
    2. King Attack Zone safety term (counts enemy attackers near the king in MG,
       weighted by attacker type and scaled by game phase)
    3. History-adjusted Late Move Reductions (LMR) — reduce less on strong history moves
    4. Optimized single-pass move scoring (avoids duplicate capture/piece lookups)
    5. Refined endgame evaluation: stronger passed-pawn scaling & bishop-pair synergy
    6. Tight 0.84 s/move safety deadline (0.16 s buffer below the 1.0 s hard limit)

Rules Compliance:
    - Uses ONLY python-chess and Python stdlib.
    - NO external engines, opening books, tablebases, position-keyed tables, pickle, or network.
    - Note: Rename bot(4).py -> bot.py inside task2/ before final submission.
"""
import time
import random
from pathlib import Path

import chess

HERE = Path(__file__).parent

# ---------------------------------------------------------------------------
# Search & Time Configuration
# ---------------------------------------------------------------------------
TIME_BUDGET = 0.84
MAX_DEPTH = 12
MAX_QUIESCENCE_DEPTH = 6
MAX_CHECK_EXTENSIONS = 3
CHECK_TIME_EVERY = 512
INF = 10_000_000
MATE_SCORE = 1_000_000
HISTORY_MAX = 150_000

# ---------------------------------------------------------------------------
# PeSTO Tapered Evaluation Values (MG / EG material)
# Indexed by chess.PAWN (1) .. chess.KING (6)
# ---------------------------------------------------------------------------
MG_VALUE = (0, 82, 337, 365, 477, 1025, 0)
EG_VALUE = (0, 94, 281, 297, 512,  936, 0)
PHASE_INC = (0, 0, 1, 1, 2, 4, 0)
MAX_PHASE = 24
MVV_VALUE = (0, 100, 320, 330, 500, 900, 20000)

# Fast mobility weights per attacked square (MG, EG)
MOB_WEIGHT_MG = (0, 0, 4, 4, 2, 1, 0)
MOB_WEIGHT_EG = (0, 0, 4, 4, 3, 2, 0)

# King danger weight by attacking piece type (N, B, R, Q)
KING_ATTACK_WEIGHT = (0, 0, 2, 2, 3, 5, 0)

# ---------------------------------------------------------------------------
# Middlegame & Endgame Piece-Square Tables (rank 8 -> rank 1, White view)
# ---------------------------------------------------------------------------
MG_PAWN = (
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
)
EG_PAWN = (
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
)

MG_KNIGHT = (
   -167, -89, -34, -49,  61, -97, -15, -107,
    -73, -41,  72,  36,  23,  62,   7,  -17,
    -47,  60,  37,  65,  84, 129,  73,   44,
     -9,  17,  19,  53,  37,  69,  18,   22,
    -13,   4,  16,  13,  28,  19,  21,   -8,
    -23,  -9,  12,  10,  19,  17,  25,  -16,
    -29, -53, -12,  -3,  -1,  18, -14,  -19,
   -105, -21, -58, -33, -17, -28, -19,  -23,
)
EG_KNIGHT = (
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
)

MG_BISHOP = (
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
)
EG_BISHOP = (
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
)

MG_ROOK = (
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
)
EG_ROOK = (
    13, 10, 18, 15, 12,  12,   8,   5,
    11, 13, 13, 11, -3,   3,   8,   3,
     7,  7,  7,  5,  4,  -3,  -5,  -3,
     4,  3, 13,  1,  2,   1,  -1,   2,
     3,  5,  8,  4, -5,  -6,  -8, -11,
    -4,  0, -5, -1, -7, -12,  -8, -16,
    -6, -6,  0,  2, -9,  -9, -11,  -3,
    -9,  2,  3, -1, -5, -13,   4, -20,
)

MG_QUEEN = (
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
)
EG_QUEEN = (
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
)

MG_KING = (
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
)
EG_KING = (
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
)

_MG_RAW = (None, MG_PAWN, MG_KNIGHT, MG_BISHOP, MG_ROOK, MG_QUEEN, MG_KING)
_EG_RAW = (None, EG_PAWN, EG_KNIGHT, EG_BISHOP, EG_ROOK, EG_QUEEN, EG_KING)

MG_W = [None] * 7
EG_W = [None] * 7
MG_B = [None] * 7
EG_B = [None] * 7
for _pt in range(1, 7):
    MG_W[_pt] = tuple(MG_VALUE[_pt] + _MG_RAW[_pt][chess.square_mirror(sq)] for sq in range(64))
    EG_W[_pt] = tuple(EG_VALUE[_pt] + _EG_RAW[_pt][chess.square_mirror(sq)] for sq in range(64))
    MG_B[_pt] = tuple(MG_VALUE[_pt] + _MG_RAW[_pt][sq] for sq in range(64))
    EG_B[_pt] = tuple(EG_VALUE[_pt] + _EG_RAW[_pt][sq] for sq in range(64))

FILE_MASKS = tuple(chess.BB_FILES[f] for f in range(8))
ADJ_FILE_MASKS = tuple(
    (FILE_MASKS[f - 1] if f > 0 else 0) | (FILE_MASKS[f + 1] if f < 7 else 0)
    for f in range(8)
)

# Precompute king zone masks (king square + all adjacent squares)
KING_ZONE_MASKS = tuple(chess.BB_KING_ATTACKS[sq] | chess.BB_SQUARES[sq] for sq in range(64))

W_PASSED_MASKS = [0] * 64
B_PASSED_MASKS = [0] * 64
for _sq in range(64):
    _f = _sq & 7
    _r = _sq >> 3
    _adj = FILE_MASKS[_f] | ADJ_FILE_MASKS[_f]
    _wm = 0
    for _rr in range(_r + 1, 8):
        _wm |= chess.BB_RANKS[_rr]
    W_PASSED_MASKS[_sq] = _adj & _wm
    _bm = 0
    for _rr in range(0, _r):
        _bm |= chess.BB_RANKS[_rr]
    B_PASSED_MASKS[_sq] = _adj & _bm

PASSED_BONUS_EG = (0, 8, 18, 32, 54, 92, 145, 0)
PASSED_BONUS_MG = (0, 0,  4,  8, 16, 28,  50, 0)


class _SearchTimeout(Exception):
    pass


def evaluate(board: chess.Board) -> int:
    """Tapered PeSTO eval + mobility + pawn structure + rook 7th + king attack zone."""
    mg_w = mg_b = eg_w = eg_b = 0
    phase = 0
    w_king_danger = 0
    b_king_danger = 0

    w_pawns = board.pieces_mask(1, True)
    b_pawns = board.pieces_mask(1, False)
    w_occ = board.occupied_co[True]
    b_occ = board.occupied_co[False]
    wk = board.king(True)
    bk = board.king(False)
    w_kzone = KING_ZONE_MASKS[wk] if wk is not None else 0
    b_kzone = KING_ZONE_MASKS[bk] if bk is not None else 0

    for pt in (1, 2, 3, 4, 5, 6):
        mw, ew, mb, eb = MG_W[pt], EG_W[pt], MG_B[pt], EG_B[pt]
        p_inc = PHASE_INC[pt]
        mmg, meg = MOB_WEIGHT_MG[pt], MOB_WEIGHT_EG[pt]
        k_wt = KING_ATTACK_WEIGHT[pt]

        w_bb = board.pieces_mask(pt, True)
        b_bb = board.pieces_mask(pt, False)

        if p_inc:
            phase += p_inc * (chess.popcount(w_bb) + chess.popcount(b_bb))

        for sq in chess.scan_forward(w_bb):
            mg_w += mw[sq]
            eg_w += ew[sq]
            if pt == 1:
                r = sq >> 3
                if (W_PASSED_MASKS[sq] & b_pawns) == 0:
                    mg_w += PASSED_BONUS_MG[r]
                    eg_w += PASSED_BONUS_EG[r]
                if (ADJ_FILE_MASKS[sq & 7] & w_pawns) == 0:
                    mg_w -= 10
                    eg_w -= 12
            elif mmg:
                atk = board.attacks_mask(sq)
                mob = chess.popcount(atk & ~w_occ)
                mg_w += mob * mmg
                eg_w += mob * meg
                if k_wt and (atk & b_kzone):
                    b_king_danger += k_wt
                if pt == 4:
                    fm = FILE_MASKS[sq & 7]
                    if (fm & w_pawns) == 0:
                        mg_w += 22 if (fm & b_pawns) == 0 else 11
                        eg_w += 10
                    if (sq >> 3) == 6:
                        mg_w += 18
                        eg_w += 26

        for sq in chess.scan_forward(b_bb):
            mg_b += mb[sq]
            eg_b += eb[sq]
            if pt == 1:
                rr = 7 - (sq >> 3)
                if (B_PASSED_MASKS[sq] & w_pawns) == 0:
                    mg_b += PASSED_BONUS_MG[rr]
                    eg_b += PASSED_BONUS_EG[rr]
                if (ADJ_FILE_MASKS[sq & 7] & b_pawns) == 0:
                    mg_b -= 10
                    eg_b -= 12
            elif mmg:
                atk = board.attacks_mask(sq)
                mob = chess.popcount(atk & ~b_occ)
                mg_b += mob * mmg
                eg_b += mob * meg
                if k_wt and (atk & w_kzone):
                    w_king_danger += k_wt
                if pt == 4:
                    fm = FILE_MASKS[sq & 7]
                    if (fm & b_pawns) == 0:
                        mg_b += 22 if (fm & w_pawns) == 0 else 11
                        eg_b += 10
                    if (sq >> 3) == 1:
                        mg_b += 18
                        eg_b += 26

    # King attack zone penalty (quadratic scaling in middlegame)
    if w_king_danger >= 4:
        mg_w -= min(180, w_king_danger * w_king_danger * 2)
    if b_king_danger >= 4:
        mg_b -= min(180, b_king_danger * b_king_danger * 2)

    # Bishop pair bonus
    if chess.popcount(board.pieces_mask(3, True)) >= 2:
        mg_w += 32
        eg_w += 46
    if chess.popcount(board.pieces_mask(3, False)) >= 2:
        mg_b += 32
        eg_b += 46

    # Doubled pawn penalty
    for fmask in FILE_MASKS:
        wc = chess.popcount(w_pawns & fmask)
        if wc > 1:
            mg_w -= 8 * (wc - 1)
            eg_w -= 14 * (wc - 1)
        bc = chess.popcount(b_pawns & fmask)
        if bc > 1:
            mg_b -= 8 * (bc - 1)
            eg_b -= 14 * (bc - 1)

    if phase > MAX_PHASE:
        phase = MAX_PHASE
    score = ((mg_w - mg_b) * phase + (eg_w - eg_b) * (MAX_PHASE - phase)) // MAX_PHASE
    return (score + 12) if board.turn else (-score + 12)


def _fast_see_positive(board: chess.Board, move: chess.Move) -> bool:
    """Fast Static Exchange Estimate check: False if capture clearly loses material."""
    if move.promotion is not None:
        return True
    if board.is_en_passant(move):
        return True
    victim = board.piece_type_at(move.to_square)
    attacker = board.piece_type_at(move.from_square)
    if victim is None or attacker is None:
        return True
    v_val = MVV_VALUE[victim]
    a_val = MVV_VALUE[attacker]
    if v_val >= a_val:
        return True
    # Only prune if capturing a lower-value piece that is defended by enemy pawns/pieces
    enemy = not board.turn
    return not board.is_attacked_by(enemy, move.to_square)


class _Searcher:
    def __init__(self, deadline: float):
        self.deadline = deadline
        self.nodes = 0
        self.killers = [[None, None] for _ in range(MAX_DEPTH + MAX_CHECK_EXTENSIONS + 24)]
        self.history = [[0] * 64 for _ in range(64)]
        self.countermoves = [[None] * 64 for _ in range(64)]

    def _check_time(self):
        self.nodes += 1
        if (self.nodes & (CHECK_TIME_EVERY - 1)) == 0 and time.perf_counter() >= self.deadline:
            raise _SearchTimeout()

    def _order_moves(self, board: chess.Board, moves: list, ply: int, prev_move=None, pv_move=None):
        """Single-pass move scoring for faster Python sorting."""
        k0, k1 = self.killers[ply] if ply < len(self.killers) else (None, None)
        cm = self.countermoves[prev_move.from_square][prev_move.to_square] if prev_move is not None else None
        hist = self.history
        is_cap = board.is_capture
        is_ep = board.is_en_passant
        pt_at = board.piece_type_at

        scored = []
        for m in moves:
            if pv_move is not None and m == pv_move:
                s = 10_000_000
            elif m.promotion is not None:
                s = 900_000 + MVV_VALUE[m.promotion]
            elif is_cap(m):
                vv = 100 if is_ep(m) else MVV_VALUE[pt_at(m.to_square) or 0]
                av = MVV_VALUE[pt_at(m.from_square) or 0]
                # Winning/equal captures get top priority; losing captures below killers
                s = (550_000 if vv >= av else 300_000) + vv * 10 - av
            elif m == k0:
                s = 220_000
            elif m == k1:
                s = 210_000
            elif cm is not None and m == cm:
                s = 180_000
            else:
                s = hist[m.from_square][m.to_square]
            scored.append((s, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def _store_quiet_cutoff(self, move: chess.Move, ply: int, depth: int, prev_move=None):
        if ply < len(self.killers) and move != self.killers[ply][0]:
            self.killers[ply][1] = self.killers[ply][0]
            self.killers[ply][0] = move
        if prev_move is not None:
            self.countermoves[prev_move.from_square][prev_move.to_square] = move
        h = self.history[move.from_square][move.to_square] + depth * depth
        self.history[move.from_square][move.to_square] = HISTORY_MAX if h > HISTORY_MAX else h

    def _side_has_pieces(self, board: chess.Board) -> bool:
        s = board.turn
        return (
            board.pieces_mask(5, s)
            | board.pieces_mask(4, s)
            | board.pieces_mask(3, s)
            | board.pieces_mask(2, s)
        ) != 0

    def quiescence(self, board: chess.Board, alpha: int, beta: int, q_depth: int, ply: int) -> int:
        self._check_time()
        stand_pat = evaluate(board)
        if q_depth <= 0:
            return stand_pat
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat

        tactical = [m for m in board.legal_moves if board.is_capture(m) or m.promotion is not None]
        if not tactical:
            return alpha
        tactical = self._order_moves(board, tactical, ply)

        for move in tactical:
            # Delta pruning & fast SEE pruning for losing captures
            if move.promotion is None:
                gain = 100 if board.is_en_passant(move) else MVV_VALUE[board.piece_type_at(move.to_square) or 0]
                if stand_pat + gain + 200 < alpha:
                    continue
                if not _fast_see_positive(board, move):
                    continue

            board.push(move)
            score = -self.quiescence(board, -beta, -alpha, q_depth - 1, ply + 1)
            board.pop()

            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def pvs(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        ext_left: int,
        prev_move=None,
        allow_null: bool = True,
    ) -> int:
        self._check_time()

        in_check = board.is_check()
        if in_check and ext_left > 0:
            depth += 1
            ext_left -= 1

        if depth <= 0:
            return self.quiescence(board, alpha, beta, MAX_QUIESCENCE_DEPTH, ply)

        if ply > 0 and (board.is_fifty_moves() or board.is_insufficient_material() or board.is_repetition(2)):
            return 0

        is_pv = (beta - alpha) > 1
        static_eval = evaluate(board) if (not in_check and not is_pv and depth <= 2) else None

        # Reverse Futility Pruning
        if static_eval is not None and static_eval - 120 * depth >= beta:
            return static_eval

        # Null Move Pruning
        if allow_null and not is_pv and depth >= 3 and not in_check and self._side_has_pieces(board):
            r = 2 if depth <= 5 else 3
            board.push(chess.Move.null())
            score = -self.pvs(board, depth - 1 - r, -beta, -beta + 1, ply + 1, ext_left, None, allow_null=False)
            board.pop()
            if score >= beta:
                return beta

        raw_moves = list(board.legal_moves)
        if not raw_moves:
            return -MATE_SCORE + ply if in_check else 0

        moves = self._order_moves(board, raw_moves, ply, prev_move)
        can_futility = (depth == 1 and static_eval is not None and static_eval + 220 <= alpha)

        best_score = -INF
        for i, move in enumerate(moves):
            is_quiet = not board.is_capture(move) and move.promotion is None

            if can_futility and i > 0 and is_quiet:
                board.push(move)
                if not board.is_check():
                    board.pop()
                    continue
                board.pop()

            board.push(move)

            if i == 0:
                score = -self.pvs(board, depth - 1, -beta, -alpha, ply + 1, ext_left, move, allow_null=True)
            else:
                red = 0
                if depth >= 3 and i >= 4 and is_quiet and not in_check and not board.is_check():
                    red = 1 if i < 10 else 2
                    # History-adjusted LMR: reduce less on moves that frequently caused cutoffs
                    if self.history[move.from_square][move.to_square] > 4000 and red > 0:
                        red -= 1

                score = -self.pvs(board, depth - 1 - red, -alpha - 1, -alpha, ply + 1, ext_left, move, allow_null=True)
                if score > alpha and red > 0:
                    score = -self.pvs(board, depth - 1, -alpha - 1, -alpha, ply + 1, ext_left, move, allow_null=True)
                if alpha < score < beta:
                    score = -self.pvs(board, depth - 1, -beta, -alpha, ply + 1, ext_left, move, allow_null=True)

            board.pop()

            if score > best_score:
                best_score = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if is_quiet:
                    self._store_quiet_cutoff(move, ply, depth, prev_move)
                break

        return best_score


def get_move(fen: str) -> str:
    """Return one legal move in lowercase UCI format within the 1.0 s time budget."""
    start = time.perf_counter()
    deadline = start + TIME_BUDGET

    board = chess.Board(fen)
    legal_moves = list(board.legal_moves)
    if len(legal_moves) == 1:
        return legal_moves[0].uci()

    best_move = legal_moves[0]
    prev_score = 0
    searcher = _Searcher(deadline)

    try:
        for depth in range(1, MAX_DEPTH + 1):
            legal_moves = searcher._order_moves(board, legal_moves, 0, pv_move=best_move)

            if depth >= 3 and abs(prev_score) < MATE_SCORE - 1000:
                window = 50
                alpha = prev_score - window
                beta = prev_score + window
            else:
                alpha = -INF
                beta = INF

            while True:
                cur_alpha, cur_beta = alpha, beta
                iter_best_move = legal_moves[0]
                iter_best_score = -INF

                for i, move in enumerate(legal_moves):
                    board.push(move)
                    if i == 0:
                        score = -searcher.pvs(board, depth - 1, -cur_beta, -cur_alpha, 1, MAX_CHECK_EXTENSIONS, move)
                    else:
                        score = -searcher.pvs(board, depth - 1, -cur_alpha - 1, -cur_alpha, 1, MAX_CHECK_EXTENSIONS, move)
                        if cur_alpha < score < cur_beta:
                            score = -searcher.pvs(board, depth - 1, -cur_beta, -cur_alpha, 1, MAX_CHECK_EXTENSIONS, move)
                    board.pop()

                    if score > iter_best_score:
                        iter_best_score = score
                        iter_best_move = move
                    if score > cur_alpha:
                        cur_alpha = score
                    if cur_alpha >= cur_beta:
                        break

                if iter_best_score <= alpha and alpha > -INF:
                    alpha = -INF
                    beta = iter_best_score + 150
                    continue
                if iter_best_score >= beta and beta < INF:
                    alpha = iter_best_score - 150
                    beta = INF
                    continue
                break

            best_move = iter_best_move
            prev_score = iter_best_score

            if iter_best_score >= MATE_SCORE - 100:
                break
            if time.perf_counter() >= deadline:
                break

    except _SearchTimeout:
        pass
    except Exception:
        return random.choice(legal_moves).uci()

    return best_move.uci()


if __name__ == "__main__":
    t0 = time.perf_counter()
    mv = get_move(chess.STARTING_FEN)
    print(f"Move: {mv} | Elapsed: {(time.perf_counter() - t0):.3f}s")
