# Connect Four Game Player Agents using MCTS

This project implements the Adversarial AI Showdown assignment: a Connect Four game engine, a scratch Monte Carlo Tree Search agent, a bonus Minimax agent with Alpha-Beta pruning, and a live text arena where both agents play against each other turn by turn.

## Files

- `connect_four.py`: Pure game engine. It handles the 6x7 board, gravity, legal moves, win detection, draw detection, copying, and text rendering.
- `mcts.py`: Scratch MCTS implementation with the four required phases: Selection, Expansion, Simulation, and Backpropagation.
- `minimax.py`: Bonus Minimax agent with Alpha-Beta pruning and a board heuristic.
- `arena.py`: Live visualization script that runs MCTS versus Minimax and prints the board after each move.

## How to Run

```bash
python arena.py
```

Optional faster demo:

```bash
python arena.py --mcts-iterations 300 --minimax-depth 3 --delay 0.1
```

Stronger but slower game:

```bash
python arena.py --mcts-iterations 3000 --minimax-depth 5 --delay 0.3
```

## How MCTS Works

Monte Carlo Tree Search estimates the value of moves by repeatedly simulating possible games from the current board. It does not need a hand-written board evaluation function.

The implementation in `mcts.py` uses four phases:

1. Selection: Starting from the root node, repeatedly choose the child with the best UCT score until reaching a terminal node or a node with unexplored moves.
2. Expansion: Pick one untried legal move, apply it to create a new game state, and attach that state as a new child node.
3. Simulation: From the new state, play random legal moves until the game ends in a win or draw.
4. Backpropagation: Walk back from the simulated leaf to the root, increasing visit counts and adding win scores. A win for the root player adds `1.0`, a draw adds `0.5`, and a loss adds `0.0`.

The UCT formula is:

```text
w_i / n_i + C * sqrt(ln(N) / n_i)
```

`w_i / n_i` is exploitation: it prefers moves that have already won often. `C * sqrt(ln(N) / n_i)` is exploration: it gives less-visited moves a chance so the search does not get stuck too early on a move that only looks good from limited evidence.

In the code, this is implemented in `mcts.py` inside `Node.best_child_uct`:

```python
exploitation = child.wins / child.visits
exploration = exploration_weight * math.sqrt(math.log(self.visits) / child.visits)
score = exploitation + exploration
```

## How Minimax Works

Minimax assumes both players play rationally. It searches future moves to a depth limit, alternating between maximizing the current player's score and minimizing the opponent's score. Alpha-Beta pruning skips branches that cannot affect the final decision, making the same result faster than plain Minimax.

Because Connect Four is too large to search completely, `minimax.py` uses a heuristic at the depth limit. This is the heuristic bottleneck: Minimax needs a human-designed scoring rule to estimate unfinished board states. The heuristic rewards center control, open two-in-a-rows, and open three-in-a-rows, while strongly penalizing opponent threats.

Minimax also follows a no-hope-chess assumption: it assumes the opponent will always choose the best available reply. This makes it principled and tactical, but it can become expensive quickly because the number of possible future boards grows exponentially with depth.

## Analysis of Findings

MCTS and Minimax behave differently because they use different assumptions:

- MCTS is probabilistic. More iterations generally improve move quality, but it may choose different moves across runs because rollouts are random.
- Minimax is deterministic except for tie-breaking. It is strong when its heuristic understands the position, but it can miss long-term ideas beyond its search depth.
- Early in the game, Minimax can be fast because the depth is fixed and Alpha-Beta pruning removes some branches.
- MCTS usually becomes more useful in complex mid-game states because it can sample many possible futures without needing a manually designed heuristic.
- Increasing `--mcts-iterations` improves MCTS but increases move time. Increasing `--minimax-depth` improves Minimax but grows much more expensive because the branching factor is up to seven legal columns per turn.

The live arena prints each move time, making it easy to compare decision speed and game outcome under different parameter settings.

## Observed Match Results

These are sample results from one set of live arena runs. Because MCTS uses random rollouts, exact winners and moves can vary between runs, but the timing pattern is consistent.

| Match | Command | Result | Timing Observation |
| --- | --- | --- | --- |
| Fast vs Fast | `python arena.py --mcts-iterations 100 --minimax-depth 2 --delay 0` | Minimax won on turn 28 | MCTS averaged about 0.14s per move; Minimax averaged about 0.005s per move. |
| Deep vs Deep | `python arena.py --mcts-iterations 2000 --minimax-depth 5 --delay 0` | Minimax won on turn 16 | MCTS averaged about 3.26s per move; Minimax averaged about 0.42s per move. |
| MCTS Heavy | `python arena.py --mcts-iterations 5000 --minimax-depth 3 --delay 0` | Minimax won on turn 32 | MCTS averaged about 5.40s per move; Minimax averaged about 0.025s per move. |

The board visualization confirmed that gravity worked correctly: every piece fell to the lowest available row in its chosen column, and stacked pieces filled upward one row at a time.

The main finding is that MCTS time increased roughly with the number of rollouts, while Minimax time increased mainly with depth. This matches the theory: MCTS uses simulation as imagination by sampling many possible future games, while Minimax searches a fixed-depth game tree and depends on Alpha-Beta pruning plus a heuristic to control the exponential complexity wall.
