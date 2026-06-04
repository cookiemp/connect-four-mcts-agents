import math
import random

from connect_four import COLUMNS, CONNECT_N, EMPTY, ROWS, ConnectFour


class MinimaxAgent:
    """
    Depth-limited Minimax agent with Alpha-Beta pruning.

    Minimax assumes both agents play optimally. Because Connect Four is too
    large to search completely, this agent searches to a fixed depth and then
    uses a heuristic score for non-terminal boards.
    """

    def __init__(self, depth=4):
        self.depth = depth

    def choose_move(self, state):
        """Evaluate every legal move and return one of the highest-scoring moves."""
        legal_moves = state.legal_moves()
        if not legal_moves:
            return None

        player = state.current_player
        best_score = -math.inf
        best_moves = []

        for move in legal_moves:
            score = self._minimax(
                state.next_state(move),
                self.depth - 1,
                -math.inf,
                math.inf,
                False,
                player,
            )
            if score > best_score:
                best_score = score
                best_moves = [move]
            elif score == best_score:
                best_moves.append(move)

        return random.choice(best_moves)

    def _minimax(self, state, depth, alpha, beta, maximizing, player):
        """Recursively search the game tree while pruning impossible choices."""
        winner = state.winner()
        if winner == player:
            # Prefer faster wins by adding the remaining depth.
            return 1_000_000 + depth
        if winner == ConnectFour.opponent(player):
            # Prefer losses that happen later if every line is losing.
            return -1_000_000 - depth
        if state.is_draw():
            return 0
        if depth == 0:
            return self._score_position(state, player)

        if maximizing:
            value = -math.inf
            for move in state.legal_moves():
                value = max(
                    value,
                    self._minimax(state.next_state(move), depth - 1, alpha, beta, False, player),
                )
                alpha = max(alpha, value)
                if alpha >= beta:
                    # The minimizing player already has a better option elsewhere.
                    break
            return value

        value = math.inf
        for move in state.legal_moves():
            value = min(
                value,
                self._minimax(state.next_state(move), depth - 1, alpha, beta, True, player),
            )
            beta = min(beta, value)
            if alpha >= beta:
                # The maximizing player already has a better option elsewhere.
                break
        return value

    def _score_position(self, state, player):
        """Heuristic evaluation used when the depth limit is reached."""
        opponent = ConnectFour.opponent(player)
        score = 0

        # Center columns are valuable because they participate in more possible
        # horizontal and diagonal four-in-a-row lines.
        center_col = COLUMNS // 2
        center_count = sum(1 for row in range(ROWS) if state.board[row][center_col] == player)
        score += center_count * 6

        for window in self._windows(state.board):
            score += self._score_window(window, player, opponent)

        return score

    def _windows(self, board):
        """Generate every group of four cells that could form a win."""
        # Horizontal windows.
        for row in range(ROWS):
            for col in range(COLUMNS - CONNECT_N + 1):
                yield [board[row][col + offset] for offset in range(CONNECT_N)]

        # Vertical windows.
        for col in range(COLUMNS):
            for row in range(ROWS - CONNECT_N + 1):
                yield [board[row + offset][col] for offset in range(CONNECT_N)]

        # Down-right diagonal windows.
        for row in range(ROWS - CONNECT_N + 1):
            for col in range(COLUMNS - CONNECT_N + 1):
                yield [board[row + offset][col + offset] for offset in range(CONNECT_N)]

        # Up-right diagonal windows.
        for row in range(CONNECT_N - 1, ROWS):
            for col in range(COLUMNS - CONNECT_N + 1):
                yield [board[row - offset][col + offset] for offset in range(CONNECT_N)]

    def _score_window(self, window, player, opponent):
        """Score one possible four-cell line for tactical threats and opportunities."""
        player_count = window.count(player)
        opponent_count = window.count(opponent)
        empty_count = window.count(EMPTY)

        if player_count == 4:
            return 100_000
        if player_count == 3 and empty_count == 1:
            return 100
        if player_count == 2 and empty_count == 2:
            return 10
        if opponent_count == 3 and empty_count == 1:
            return -120
        if opponent_count == 2 and empty_count == 2:
            return -8
        return 0
