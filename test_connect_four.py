import unittest

from connect_four import PLAYER_ONE, PLAYER_TWO, ConnectFour
from mcts import MCTSAgent
from minimax import MinimaxAgent


class ConnectFourTests(unittest.TestCase):
    def test_gravity_places_piece_at_lowest_open_row(self):
        game = ConnectFour()

        first_row = game.make_move(3)
        second_row = game.make_move(3)

        self.assertEqual(first_row, 5)
        self.assertEqual(second_row, 4)
        self.assertEqual(game.board[5][3], PLAYER_ONE)
        self.assertEqual(game.board[4][3], PLAYER_TWO)

    def test_horizontal_win_detection(self):
        game = ConnectFour()
        game.board[5][0] = PLAYER_ONE
        game.board[5][1] = PLAYER_ONE
        game.board[5][2] = PLAYER_ONE
        game.board[5][3] = PLAYER_ONE

        self.assertEqual(game.winner(), PLAYER_ONE)

    def test_vertical_win_detection(self):
        game = ConnectFour()
        for row in range(2, 6):
            game.board[row][0] = PLAYER_TWO

        self.assertEqual(game.winner(), PLAYER_TWO)

    def test_diagonal_win_detection(self):
        game = ConnectFour()
        for row, col in ((5, 0), (4, 1), (3, 2), (2, 3)):
            game.board[row][col] = PLAYER_ONE

        self.assertEqual(game.winner(), PLAYER_ONE)

    def test_agents_return_legal_moves(self):
        game = ConnectFour()

        self.assertIn(MCTSAgent(iterations=5, seed=1).choose_move(game), game.legal_moves())
        self.assertIn(MinimaxAgent(depth=1).choose_move(game), game.legal_moves())


if __name__ == "__main__":
    unittest.main()
