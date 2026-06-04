ROWS = 6
COLUMNS = 7
EMPTY = 0
PLAYER_ONE = 1
PLAYER_TWO = 2
CONNECT_N = 4


class ConnectFour:
    """
    Game engine for Connect Four.

    This class owns only the rules of the game: board state, gravity, legal
    moves, turn switching, win detection, draw detection, and rendering. It is
    intentionally independent from MCTS and Minimax so the AI modules can search
    over game states without duplicating game-rule logic.
    """

    def __init__(self, board=None, current_player=PLAYER_ONE):
        self.board = board if board is not None else self.create_board()
        self.current_player = current_player

    @staticmethod
    def create_board():
        """Create an empty 6x7 board where 0 means an empty cell."""
        return [[EMPTY for _ in range(COLUMNS)] for _ in range(ROWS)]

    def copy(self):
        """Return a deep copy so search agents can simulate without mutating the real game."""
        return ConnectFour([row[:] for row in self.board], self.current_player)

    @staticmethod
    def opponent(player):
        return PLAYER_TWO if player == PLAYER_ONE else PLAYER_ONE

    def legal_moves(self):
        """A column is legal when its top cell is still empty."""
        return [col for col in range(COLUMNS) if self.board[0][col] == EMPTY]

    def is_legal_move(self, column):
        return 0 <= column < COLUMNS and self.board[0][column] == EMPTY

    def make_move(self, column):
        """Drop the current player's piece into a column using Connect Four gravity."""
        if not self.is_legal_move(column):
            raise ValueError(f"Column {column} is full or out of range.")

        # Scan from the bottom upward so the piece lands on the lowest open row.
        for row in range(ROWS - 1, -1, -1):
            if self.board[row][column] == EMPTY:
                self.board[row][column] = self.current_player
                self.current_player = self.opponent(self.current_player)
                return row

        raise ValueError(f"Column {column} is full.")

    def next_state(self, column):
        """Return the board that would result from a move, leaving this state unchanged."""
        state = self.copy()
        state.make_move(column)
        return state

    def winner(self):
        """Return the winning player if any four connected pieces exist."""
        # Only four directions are needed; the opposite directions are covered
        # when scanning from other starting cells.
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))

        for row in range(ROWS):
            for col in range(COLUMNS):
                player = self.board[row][col]
                if player == EMPTY:
                    continue

                for row_step, col_step in directions:
                    if self._has_four_from(row, col, row_step, col_step, player):
                        return player

        return None

    def _has_four_from(self, row, col, row_step, col_step, player):
        """Check whether one direction from a starting cell contains four pieces."""
        for offset in range(CONNECT_N):
            next_row = row + row_step * offset
            next_col = col + col_step * offset
            if not (0 <= next_row < ROWS and 0 <= next_col < COLUMNS):
                return False
            if self.board[next_row][next_col] != player:
                return False
        return True

    def is_draw(self):
        return self.winner() is None and not self.legal_moves()

    def is_terminal(self):
        return self.winner() is not None or self.is_draw()

    def render(self):
        """Render the board as a text grid for the live arena."""
        symbols = {EMPTY: ".", PLAYER_ONE: "X", PLAYER_TWO: "O"}
        lines = ["  " + " ".join(str(col) for col in range(COLUMNS))]
        for row in self.board:
            lines.append("| " + " ".join(symbols[cell] for cell in row) + " |")
        lines.append("  " + "-" * (COLUMNS * 2 - 1))
        return "\n".join(lines)
