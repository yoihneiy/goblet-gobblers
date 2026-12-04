"""Student agent: edit ONLY this file.

Iterative-deepening negamax alpha-beta search on bitboards, with
  - a transposition table (exact packed-integer keys, so no hash collisions),
  - move ordering: transposition-table move, immediate wins, killer moves, history heuristic,
  - a leaf check for wins available to the side to move (a "one-ply quiescence"),
  - a heuristic evaluation built on open lines, gobbling threats and piece sizes,
  - time management with a safety margin below the 2-second limit.

Board encoding (internal): six 16-bit integers, one per (player, size):
  bb[0..2] = player 1's small, medium, large;  bb[3..5] = player 2's small, medium, large.
Bit (r * 4 + c) is set when that player's piece of that size sits on cell (r, c).
Reserves are a list of six counts in the same order.
A move is an int: size | dest << 2 | (src + 1) << 6, where src == -1 means "place from reserve".
"""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES,
                     check_move_validity)
from constants import *
import constants
import numpy as np
import random
import time

FULL = 0xFFFF
WIN = 1_000_000
WIN_THRESHOLD = WIN - 1000          # scores beyond this are forced wins / losses
INF = 10 * WIN

TIME_BUDGET = 1.45                  # seconds we allow ourselves per step (limit is 2.0)
MAX_DEPTH = 64

EXACT, LOWER, UPPER = 0, 1, 2

# Evaluation weights for an "open" line (only one player's top pieces in it), by piece count.
LINE_WEIGHTS = {3: (0, 2, 12, 0), 4: (0, 2, 10, 40, 0)}
THREAT_TO_MOVE = 0                  # handled by the leaf win check instead
THREAT_SINGLE = 120                 # opponent (not to move) has one winning threat
THREAT_DOUBLE = 4000                # opponent has two threats on different cells: usually lost
RESERVE_VALUE = (0, 2, 5)           # value of holding a small / medium / large in reserve
TOP_SIZE_VALUE = (0, 1, 3)          # value of a top piece on the board by size
GOBBLED_VALUE = 3                   # an opponent piece buried under one of ours
DRAW_CONTEMPT = 60                  # a draw (ply cap or repeated position) counts this much against us


class _Timeout(Exception):
    pass


def _bit_index(b):
    return b.bit_length() - 1


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0
        self.tt = {}
        self.rng = random.Random()
        self.obstacle = None
        self.lines = None
        self.line_list = None
        self.seen = set()                 # positions that occurred in this game (repetition check)
        self.root_player = None

    # ------------------------------------------------------------------ setup helpers

    def _load(self, board, reserves):
        bb = [0] * 6
        obs = 0
        for r in range(4):
            for c in range(4):
                bit = 1 << (r * 4 + c)
                for s in range(3):
                    v = int(board[r, c, s])
                    if v == 1:
                        bb[s] |= bit
                    elif v == 2:
                        bb[3 + s] |= bit
                    elif v == OBSTACLE:
                        obs |= bit
        res = [int(reserves[1, s]) for s in range(3)] + [int(reserves[2, s]) for s in range(3)]
        return bb, res, obs

    def _setup_lines(self, obs):
        wl = constants.WIN_LENGTH
        masks = []
        for line in LINES[wl]:
            m = 0
            for r, c in line:
                m |= 1 << (r * 4 + c)
            if not m & obs:
                masks.append(m)
        self.lines = masks
        self.win_len = wl
        self.weights = LINE_WEIGHTS[wl]
        # For each cell, the live lines through it.
        self.cell_lines = [[m for m in masks if m >> i & 1] for i in range(16)]

    # ------------------------------------------------------------------ board primitives

    def _tops(self):
        s1, m1, l1, s2, m2, l2 = self.bb
        any_l = l1 | l2
        any_ml = m1 | m2 | any_l
        return l1 | (m1 & ~any_l) | (s1 & ~any_ml), l2 | (m2 & ~any_l) | (s2 & ~any_ml)

    def _winner_after(self, mover):
        """Winner right after `mover` moved; the opponent's line is checked first (uncover rule)."""
        t1, t2 = self._tops()
        if mover == 1:
            mine, theirs = t1, t2
        else:
            mine, theirs = t2, t1
        lines = self.lines
        for m in lines:
            if theirs & m == m:
                return 3 - mover
        for m in lines:
            if mine & m == m:
                return mover
        return 0

    def _gen_moves(self, player):
        s1, m1, l1, s2, m2, l2 = self.bb
        any_l = l1 | l2
        any_ml = m1 | m2 | any_l
        free = FULL & ~self.obs
        dest = (free & ~(s1 | s2 | any_ml), free & ~any_ml, free & ~any_l)
        k = 0 if player == 1 else 3
        res = self.res
        moves = []
        append = moves.append
        for s in (2, 1, 0):
            if res[k + s]:
                d = dest[s]
                while d:
                    low = d & -d
                    append(s | (_bit_index(low) << 2))
                    d ^= low
        if self.allow_moves:
            bb = self.bb
            own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2])
            for s in (2, 1, 0):
                src = own_top[s]
                while src:
                    sb = src & -src
                    src ^= sb
                    si = _bit_index(sb)
                    d = dest[s] & ~sb
                    tag = s | ((si + 1) << 6)
                    while d:
                        low = d & -d
                        append(tag | (_bit_index(low) << 2))
                        d ^= low
        return moves

    def _apply(self, player, mv):
        s = mv & 3
        k = (0 if player == 1 else 3) + s
        src = (mv >> 6) - 1
        if src < 0:
            self.res[k] -= 1
        else:
            self.bb[k] &= ~(1 << src)
        self.bb[k] |= 1 << ((mv >> 2) & 15)

    def _undo(self, player, mv):
        s = mv & 3
        k = (0 if player == 1 else 3) + s
        src = (mv >> 6) - 1
        self.bb[k] &= ~(1 << ((mv >> 2) & 15))
        if src < 0:
            self.res[k] += 1
        else:
            self.bb[k] |= 1 << src

    def _key(self, player):
        b = self.bb
        r = self.res
        return (b[0] | b[1] << 16 | b[2] << 32 | b[3] << 48 | b[4] << 64 | b[5] << 80
                | (r[0] | r[1] << 2 | r[2] << 4 | r[3] << 6 | r[4] << 8 | r[5] << 10) << 96
                | player << 108)

    # ------------------------------------------------------------------ tactics / evaluation

    def _threat_cells(self, player):
        """Cells where `player` could complete a line with one piece it can safely bring there.

        A line counts when `player` has WIN_LENGTH - 1 top pieces on it and the last cell's top is
        smaller than a piece the player can bring: a reserve piece, or one of its own top pieces
        from outside the line whose lifting does not reveal an opponent piece.
        Returns a bitmask of such target cells.
        """
        s1, m1, l1, s2, m2, l2 = self.bb
        any_l = l1 | l2
        any_m = m1 | m2
        any_s = s1 | s2
        t1, t2 = self._tops()
        if player == 1:
            mine, k, opp_s, opp_m = t1, 0, s2, m2
        else:
            mine, k, opp_s, opp_m = t2, 3, s1, m1
        need = self.win_len - 1
        res = self.res
        bb = self.bb
        # Own top pieces by size.
        my_l = bb[k + 2]
        my_m = bb[k + 1] & ~any_l
        my_s = bb[k] & ~(any_m | any_l)
        targets = 0
        for m in self.lines:
            x = mine & m
            if x.bit_count() != need:
                continue
            cell = m & ~x
            if cell & any_l:
                continue                  # nothing covers a large
            if cell & any_m:
                tsize = 1
            elif cell & any_s:
                tsize = 0
            else:
                tsize = -1
            ok = False
            for s in range(tsize + 1, 3):
                if res[k + s]:
                    ok = True
                    break
            if not ok:
                # A board piece of a larger size, from outside the line, not uncovering the opponent.
                for s in range(max(tsize + 1, 0), 3):
                    src = (my_s, my_m, my_l)[s] & ~m
                    while src:
                        sb = src & -src
                        src ^= sb
                        # The piece revealed under sb (largest smaller piece) must not be the opponent's.
                        if s == 2:
                            if sb & any_m:
                                revealed_opp = sb & opp_m
                            elif sb & any_s:
                                revealed_opp = sb & opp_s
                            else:
                                revealed_opp = 0
                        elif s == 1:
                            revealed_opp = sb & opp_s
                        else:
                            revealed_opp = 0
                        if not revealed_opp:
                            ok = True
                            break
                    if ok:
                        break
            if ok:
                targets |= cell
        return targets

    def _evaluate(self, player):
        """Static score of the position for `player`, who is to move."""
        t1, t2 = self._tops()
        if player == 1:
            mine, theirs = t1, t2
        else:
            mine, theirs = t2, t1
        w = self.weights
        score = 0
        for m in self.lines:
            a = mine & m
            b = theirs & m
            if a:
                if not b:
                    score += w[a.bit_count()]
            elif b:
                score -= w[b.bit_count()]

        bb = self.bb
        s1, m1, l1, s2, m2, l2 = bb
        any_l = l1 | l2
        any_m = m1 | m2
        # Top pieces by size (large tops can never be covered).
        if player == 1:
            ms, mm, ml, os_, om, ol = s1, m1, l1, s2, m2, l2
            k, ok = 0, 3
        else:
            ms, mm, ml, os_, om, ol = s2, m2, l2, s1, m1, l1
            k, ok = 3, 0
        score += TOP_SIZE_VALUE[2] * (ml.bit_count() - ol.bit_count())
        score += TOP_SIZE_VALUE[1] * ((mm & ~any_l).bit_count() - (om & ~any_l).bit_count())
        # Gobbled pieces: opponent pieces covered by our top pieces (and vice versa).
        gob_me = (os_ & mine) | (om & mine)
        gob_them = (ms & theirs) | (mm & theirs)
        score += GOBBLED_VALUE * (gob_me.bit_count() - gob_them.bit_count())
        res = self.res
        for s in (1, 2):
            score += RESERVE_VALUE[s] * (res[k + s] - res[ok + s])

        # Threats of the opponent (who moves after us): one we can maybe block, two usually win.
        opp = 3 - player
        th = self._threat_cells(opp)
        if th:
            if th & (th - 1):
                score -= THREAT_DOUBLE
            else:
                score -= THREAT_SINGLE
        mine_th = self._threat_cells(player)
        if mine_th:
            score += THREAT_SINGLE // 2
        return score

    # ------------------------------------------------------------------ search

    def _leaf(self, player, dist):
        if self._threat_cells(player):
            return WIN - dist - 1
        return self._evaluate(player)

    def _order(self, moves, player, tt_move, dist):
        hist = self.history[player]
        killers = self.killers[dist] if dist < len(self.killers) else ()
        scored = []
        for mv in moves:
            if mv == tt_move:
                sc = 1 << 40
            elif mv in killers:
                sc = 1 << 30
            else:
                sc = hist.get(mv, 0)
            scored.append((sc, mv))
        scored.sort(reverse=True)
        return [mv for _, mv in scored]

    def _negamax(self, player, depth, alpha, beta, ply, dist):
        self.nodes += 1
        if not self.nodes & 255 and time.perf_counter() > self.deadline:
            raise _Timeout
        if depth <= 0:
            return self._leaf(player, dist)

        alpha_orig = alpha
        key = self._key(player)
        if key in self.seen:
            # Back to a position of the actual game: no progress, scored like a draw.
            return -DRAW_CONTEMPT if player == self.root_player else DRAW_CONTEMPT
        use_tt = ply + depth < MAX_PLIES
        tt_move = None
        if use_tt:
            e = self.tt.get(key)
            if e is not None:
                e_depth, flag, val, tt_move = e
                if e_depth >= depth:
                    if val > WIN_THRESHOLD:
                        val -= dist
                    elif val < -WIN_THRESHOLD:
                        val += dist
                    if flag == EXACT:
                        return val
                    if flag == LOWER:
                        if val > alpha:
                            alpha = val
                    elif val < beta:
                        beta = val
                    if alpha >= beta:
                        return val

        moves = self._gen_moves(player)
        if not moves:
            return -(WIN - dist)            # no legal move: the mover loses
        moves = self._order(moves, player, tt_move, dist)

        opp = 3 - player
        best = -INF
        best_mv = moves[0]
        first = True
        for mv in moves:
            self._apply(player, mv)
            w = self._winner_after(player)
            if w == player:
                v = WIN - dist - 1
            elif w:
                v = -(WIN - dist - 1)
            elif ply + 1 >= MAX_PLIES:
                v = -DRAW_CONTEMPT if player == self.root_player else DRAW_CONTEMPT
            elif first:
                v = -self._negamax(opp, depth - 1, -beta, -alpha, ply + 1, dist + 1)
            else:
                # Principal variation search: null window first, re-search on a fail high.
                v = -self._negamax(opp, depth - 1, -alpha - 1, -alpha, ply + 1, dist + 1)
                if alpha < v < beta:
                    v = -self._negamax(opp, depth - 1, -beta, -alpha, ply + 1, dist + 1)
            self._undo(player, mv)
            first = False
            if v > best:
                best = v
                best_mv = mv
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        # Cutoff: remember this move as a killer and in the history table.
                        if dist < len(self.killers):
                            ks = self.killers[dist]
                            if mv not in ks:
                                ks.insert(0, mv)
                                del ks[2:]
                        h = self.history[player]
                        h[mv] = h.get(mv, 0) + depth * depth
                        break

        if use_tt:
            store = best
            if store > WIN_THRESHOLD:
                store += dist
            elif store < -WIN_THRESHOLD:
                store -= dist
            if best <= alpha_orig:
                flag = UPPER
            elif best >= beta:
                flag = LOWER
            else:
                flag = EXACT
            self.tt[key] = (depth, flag, store, best_mv)
        return best

    def _search_root(self, player, depth, moves, alpha=-INF, beta=INF):
        """Search every root move to `depth`. Updates self.best_so_far as moves complete."""
        opp = 3 - player
        best = -INF
        best_mv = moves[0]
        ply = self.ply
        scores = {}
        for i, mv in enumerate(moves):
            self._apply(player, mv)
            w = self._winner_after(player)
            try:
                if w == player:
                    v = WIN - 1
                elif w:
                    v = -(WIN - 1)
                elif ply + 1 >= MAX_PLIES:
                    v = -DRAW_CONTEMPT
                elif i == 0:
                    v = -self._negamax(opp, depth - 1, -beta, -max(alpha, best), ply + 1, 1)
                else:
                    a = max(alpha, best)
                    v = -self._negamax(opp, depth - 1, -a - 1, -a, ply + 1, 1)
                    if v > a:
                        v = -self._negamax(opp, depth - 1, -beta, -a, ply + 1, 1)
            finally:
                self._undo(player, mv)
            scores[mv] = v
            if v > best:
                best = v
                best_mv = mv
                # Safe to use even if this iteration is interrupted: it beat the previous best.
                self.partial_best = (best, best_mv)
            if best >= WIN_THRESHOLD:
                break
        return best, best_mv, scores

    # ------------------------------------------------------------------ entry point

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play."""
        start = time.perf_counter()
        try:
            mv = self._think(board, reserves, player, start)
            if mv is not None and check_move_validity(board, reserves, player, mv):
                return mv
        except Exception:
            pass
        # Safety net: never return an illegal move.
        return random_move(board, reserves, player)

    def _think(self, board, reserves, player, start):
        self.deadline = start + TIME_BUDGET
        self.allow_moves = bool(constants.ALLOW_MOVES)
        self.bb, self.res, obs = self._load(board, reserves)
        if self.lines is None or obs != self.obs or self.win_len != constants.WIN_LENGTH:
            self.obs = obs
            self._setup_lines(obs)
        self.obs = obs
        self.root_player = player
        self.seen.add(self._key(player))
        self.ply = 2 * self.calls + player - 1 if self.allow_moves else 0
        self.calls += 1
        self.nodes = 0
        self.history = {1: {}, 2: {}}
        self.killers = [[] for _ in range(MAX_DEPTH + 2)]
        if len(self.tt) > 600_000:        # ~125 MB at most; a full game reaches ~300k entries
            self.tt.clear()

        moves = self._gen_moves(player)
        if not moves:
            return None
        if len(moves) == 1:
            return self._to_move(moves[0])

        # 1. Take an immediate win; 2. drop moves that lose at once (uncover rule).
        safe = []
        for mv in moves:
            self._apply(player, mv)
            w = self._winner_after(player)
            self._undo(player, mv)
            if w == player:
                return self._to_move(mv)
            if w == 0:
                safe.append(mv)
        if not safe:
            return self._to_move(moves[0])
        self.rng.shuffle(safe)            # break ties differently from game to game
        moves = safe

        best_mv = moves[0]
        self.partial_best = None
        last_time = 0.0
        for depth in range(1, MAX_DEPTH + 1):
            t0 = time.perf_counter()
            # Do not start an iteration that clearly cannot finish.
            if depth > 2 and t0 + last_time * 3 > self.deadline:
                break
            self.partial_best = None
            try:
                value, mv, scores = self._search_root(player, depth, moves)
            except _Timeout:
                if self.partial_best is not None and self.partial_best[1] != moves[0]:
                    # A move that beat the previous best in the unfinished iteration.
                    best_mv = self.partial_best[1]
                break
            best_mv = mv
            last_time = time.perf_counter() - t0
            moves.sort(key=lambda m: scores.get(m, -INF), reverse=True)
            self.last_depth = depth
            if value >= WIN_THRESHOLD or value <= -WIN_THRESHOLD:
                break
        # Remember the position after our move, so the search avoids coming back to it.
        self._apply(player, best_mv)
        self.seen.add(self._key(3 - player))
        self._undo(player, best_mv)
        return self._to_move(best_mv)

    @staticmethod
    def _to_move(mv):
        src = (mv >> 6) - 1
        dst = (mv >> 2) & 15
        return Move(None if src < 0 else divmod(src, 4), divmod(dst, 4), mv & 3)
