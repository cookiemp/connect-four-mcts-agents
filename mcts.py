import math
import random

from connect_four import ConnectFour


class Node:
    """
    One state in the Monte Carlo search tree.

    Each node stores the board state reached by `move`, its parent pointer for
    backpropagation, visit/win statistics for UCT, and the legal moves that have
    not yet been expanded into child nodes.
    """

    def __init__(self, state, parent=None, move=None, root_player=None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children = []
        self.visits = 0
        self.wins = 0.0
        self.untried_moves = state.legal_moves()
        self.root_player = root_player if root_player is not None else state.current_player

    def is_fully_expanded(self):
        return not self.untried_moves

    def best_child_uct(self, exploration_weight):
        """Select the child with the highest UCT score during the selection phase."""
        best_score = -float("inf")
        best_children = []

        for child in self.children:
            if child.visits == 0:
                # Unvisited children get priority so every expanded move is sampled.
                score = float("inf")
            else:
                # UCT = exploitation + exploration.
                # exploitation: prefer moves with strong observed win rates.
                # exploration: prefer moves that have been visited less often.
                exploitation = child.wins / child.visits
                exploration = exploration_weight * math.sqrt(math.log(self.visits) / child.visits)
                score = exploitation + exploration

            if score > best_score:
                best_score = score
                best_children = [child]
            elif score == best_score:
                best_children.append(child)

        return random.choice(best_children)

    def most_visited_child(self):
        """Choose the final move by robustness: the move searched most often."""
        return max(self.children, key=lambda child: child.visits)


class MCTSAgent:
    """
    Monte Carlo Tree Search agent implemented from scratch.

    For each move, the agent builds a temporary search tree from the current
    board and repeats the four MCTS phases: Selection, Expansion, Simulation,
    and Backpropagation.
    """

    def __init__(self, iterations=1200, exploration_weight=math.sqrt(2), seed=None):
        self.iterations = iterations
        self.exploration_weight = exploration_weight
        if seed is not None:
            random.seed(seed)

    def choose_move(self, state):
        legal_moves = state.legal_moves()
        if not legal_moves:
            return None
        if len(legal_moves) == 1:
            return legal_moves[0]

        root = Node(state.copy(), root_player=state.current_player)

        for _ in range(self.iterations):
            # 1. Selection: follow UCT until a node has unexpanded moves.
            node = self._select(root)

            # 2. Expansion: add one new child state to the tree.
            if not node.state.is_terminal() and node.untried_moves:
                node = self._expand(node)

            # 3. Simulation: play a random rollout from the selected state.
            winner = self._simulate(node.state.copy())

            # 4. Backpropagation: update visits/wins along the path to root.
            self._backpropagate(node, winner)

        return root.most_visited_child().move

    def _select(self, node):
        """Walk down fully expanded nodes using UCT until expansion is possible."""
        while not node.state.is_terminal() and node.is_fully_expanded():
            node = node.best_child_uct(self.exploration_weight)
        return node

    def _expand(self, node):
        """Create exactly one child from an untried legal move."""
        move = node.untried_moves.pop(random.randrange(len(node.untried_moves)))
        child_state = node.state.next_state(move)
        child = Node(child_state, parent=node, move=move, root_player=node.root_player)
        node.children.append(child)
        return child

    def _simulate(self, state):
        """Randomly play until a terminal board is reached, then return the winner."""
        while not state.is_terminal():
            state.make_move(random.choice(state.legal_moves()))
        return state.winner()

    def _backpropagate(self, node, winner):
        """Update each ancestor with the rollout result from the root player's view."""
        while node is not None:
            node.visits += 1
            if winner == node.root_player:
                node.wins += 1.0
            elif winner is None:
                node.wins += 0.5
            node = node.parent
