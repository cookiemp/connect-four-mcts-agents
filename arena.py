import argparse
import time

from connect_four import PLAYER_ONE, PLAYER_TWO, ConnectFour
from mcts import MCTSAgent
from minimax import MinimaxAgent


def run_match(mcts_iterations=1200, minimax_depth=4, delay=0.6):
    """Run a live text-board match between MCTS and Minimax."""
    game = ConnectFour()
    agents = {
        PLAYER_ONE: ("MCTS", MCTSAgent(iterations=mcts_iterations)),
        PLAYER_TWO: ("Minimax", MinimaxAgent(depth=minimax_depth)),
    }

    print("Connect Four: MCTS (X) vs Minimax (O)")
    print(game.render())

    turn = 1
    while not game.is_terminal():
        player = game.current_player
        name, agent = agents[player]

        # Agents receive a copy so they can search without changing the live board.
        start = time.perf_counter()
        move = agent.choose_move(game.copy())
        elapsed = time.perf_counter() - start

        if move is None:
            break

        game.make_move(move)
        print(f"\nTurn {turn}: {name} plays column {move} ({elapsed:.3f}s)")
        print(game.render())

        turn += 1
        if delay > 0:
            time.sleep(delay)

    winner = game.winner()
    if winner is None:
        print("\nResult: Draw")
    else:
        print(f"\nResult: {agents[winner][0]} wins")


def main():
    parser = argparse.ArgumentParser(description="Live Connect Four arena.")
    parser.add_argument("--mcts-iterations", type=int, default=1200)
    parser.add_argument("--minimax-depth", type=int, default=4)
    parser.add_argument("--delay", type=float, default=0.6)
    args = parser.parse_args()

    run_match(args.mcts_iterations, args.minimax_depth, args.delay)


if __name__ == "__main__":
    main()
