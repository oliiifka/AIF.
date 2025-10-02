
import argparse
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple, Optional, Iterable, Set, Dict
import sys
import heapq

# Orientation IDs
N, NE, E, SE, S, SW, W, NW = range(8)
ORI_TO_VEC = {
    N:  (-1,  0),
    NE: (-1, +1),
    E:  ( 0, +1),
    SE: (+1, +1),
    S:  (+1,  0),
    SW: (+1, -1),
    W:  ( 0, -1),
    NW: (-1, -1),
}

@dataclass(frozen=True)
class State:
    x: int
    y: int
    o: int

    def as_tuple(self) -> Tuple[int,int,int]:
        return (self.x, self.y, self.o)

@dataclass
class Node:
    state: State
    g: int
    depth: int
    op: Optional[str]
    parent: Optional['Node'] = None

@dataclass
class SearchResult:
    goal: Optional[Node]
    explored_count: int
    frontier_size_end: int



def parse_map_file(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    dims = lines[0].replace(',', ' ').split()
    rows, cols = map(int, dims[:2])
    grid = []
    for i in range(1, 1+rows):
        row_vals = list(map(int, lines[i].split()))
        if len(row_vals) != cols:
            raise ValueError(f"Row {i} has {len(row_vals)} columns but expected {cols}")
        grid.append(row_vals)
    sx, sy, so = map(int, lines[1+rows].replace(',', ' ').split()[:3])
    tx, ty, to = map(int, lines[2+rows].replace(',', ' ').split()[:3])
    start = State(sx, sy, so)
    target_irrelevant = (to == 8)
    target = State(tx, ty, (to if to != 8 else 0))
    return grid, start, target, target_irrelevant


def in_bounds(grid: List[List[int]], x: int, y: int) -> bool:
    return 0 <= x < len(grid) and 0 <= y < len(grid[0])

@dataclass
class Problem:
    grid: List[List[int]]
    start: State
    target: State
    target_orientation_irrelevant: bool

    def is_goal(self, s: State) -> bool:
        if not (s.x == self.target.x and s.y == self.target.y):
            return False
        if self.target_orientation_irrelevant:
            return True
        return s.o == self.target.o

    def successors(self, n: Node) -> Iterable[Tuple[str, State, int]]:
        x, y, o = n.state.x, n.state.y, n.state.o
        # MOVE
        dx, dy = ORI_TO_VEC[o]
        nx, ny = x + dx, y + dy
        if in_bounds(self.grid, nx, ny):
            move_cost = self.grid[nx][ny]
            yield ('MOVE', State(nx, ny, o), move_cost)
        # ROT_CW
        yield ('ROT_CW', State(x, y, (o + 1) % 8), 1)
        # ROT_CCW
        yield ('ROT_CCW', State(x, y, (o - 1) % 8), 1)



def reconstruct_path(goal: Node) -> List[Node]:
    seq = []
    cur = goal
    while cur is not None:
        seq.append(cur)
        cur = cur.parent
    seq.reverse()
    return seq

# BFS
def bfs(problem: Problem) -> SearchResult:
    start_node = Node(problem.start, g=0, depth=0, op=None, parent=None)
    if problem.is_goal(start_node.state):
        return SearchResult(start_node, explored_count=0, frontier_size_end=1)
    frontier = deque([start_node])
    explored: Set[Tuple[int,int,int]] = set()
    in_frontier: Set[Tuple[int,int,int]] = {start_node.state.as_tuple()}
    while frontier:
        node = frontier.popleft()
        in_frontier.discard(node.state.as_tuple())
        if node.state.as_tuple() in explored:
            continue
        explored.add(node.state.as_tuple())
        if problem.is_goal(node.state):
            return SearchResult(node, explored_count=len(explored), frontier_size_end=len(frontier))
        for op, s2, c in problem.successors(node):
            tup = s2.as_tuple()
            if tup in explored or tup in in_frontier:
                continue
            child = Node(s2, g=node.g + c, depth=node.depth + 1, op=op, parent=node)
            frontier.append(child)
            in_frontier.add(tup)
    return SearchResult(None, explored_count=len(explored), frontier_size_end=len(frontier))

# DFS
def dfs(problem: Problem, depth_limit: Optional[int] = None) -> SearchResult:
    start_node = Node(problem.start, g=0, depth=0, op=None, parent=None)
    stack: List[Node] = [start_node]
    explored: Set[Tuple[int,int,int]] = set()
    in_stack: Set[Tuple[int,int,int]] = {start_node.state.as_tuple()}
    while stack:
        node = stack.pop()
        in_stack.discard(node.state.as_tuple())
        if node.state.as_tuple() in explored:
            continue
        explored.add(node.state.as_tuple())
        if problem.is_goal(node.state):
            return SearchResult(node, explored_count=len(explored), frontier_size_end=len(stack))
        if depth_limit is not None and node.depth >= depth_limit:
            continue
        succs = list(problem.successors(node))
        for op, s2, c in reversed(succs):
            tup = s2.as_tuple()
            if tup in explored or tup in in_stack:
                continue
            child = Node(s2, g=node.g + c, depth=node.depth + 1, op=op, parent=node)
            stack.append(child)
            in_stack.add(tup)
    return SearchResult(None, explored_count=len(explored), frontier_size_end=len(stack))



def print_trace(algo_name: str, res: SearchResult):
    if res.goal is None:
        print("No solution found.")
        return
    path = reconstruct_path(res.goal)
    for i, node in enumerate(path):
        line = f"(d={node.depth}, g(n)={node.g}, op={node.op if node.op else '-'}, S=({node.state.x},{node.state.y},{node.state.o}))"
        if i == 0:
            print("Node 0 (starting node)")
        else:
            print(f"Node {i}")
        print(line)
        if i < len(path) - 1:
            print(f"Operator {i+1}")
            print(path[i+1].op)
    print(f"Total number of items in explored list: {res.explored_count}")
    print(f"Total number of items in frontier: {res.frontier_size_end}")


def solve_file(path: str, algo: str):
    grid, start, target, target_irrel = parse_map_file(path)
    problem = Problem(grid, start, target, target_irrel)
    algo = algo.lower()
    if algo == 'bfs':
        res = bfs(problem)
    elif algo == 'dfs':
        res = dfs(problem)
    else:
        raise ValueError("--algo must be bfs or dfs")
    print_trace(algo, res)




#A*

def heuristic_chebyshev(s: State, goal: State) -> int:
    dx = abs(s.x - goal.x)
    dy = abs(s.y - goal.y)
    return max(dx, dy)

def astar(problem: Problem) -> SearchResult:
    start_node = Node(problem.start, g=0, depth=0, op=None, parent=None)
    if problem.is_goal(start_node.state):
        return SearchResult(start_node, explored_count=0, frontier_size_end=1)

    open_heap: List[Tuple[int,int,int,Node]] = [] 
    tie = 0
    heapq.heappush(open_heap, (heuristic_chebyshev(problem.start, problem.target), tie, 0, start_node))

    explored: Set[Tuple[int,int,int]] = set()
    g_score: Dict[Tuple[int,int,int], int] = {start_node.state.as_tuple(): 0}

    while open_heap:
        f, _, _, node = heapq.heappop(open_heap)
        state_key = node.state.as_tuple()
        if node.g != g_score.get(state_key, float('inf')):
            continue
        explored.add(state_key)

        if problem.is_goal(node.state):
            return SearchResult(node, explored_count=len(explored), frontier_size_end=len(open_heap))

        for op, s2, cost in problem.successors(node):
            next_key = s2.as_tuple()
            tentative_g = node.g + cost
            if tentative_g < g_score.get(next_key, float('inf')):
                g_score[next_key] = tentative_g
                tie += 1
                child = Node(s2, g=tentative_g, depth=node.depth + 1, op=op, parent=node)
                heapq.heappush(open_heap, (tentative_g + heuristic_chebyshev(s2, problem.target), tie, tentative_g, child))

    return SearchResult(None, explored_count=len(explored), frontier_size_end=len(open_heap))



def main():
    p = argparse.ArgumentParser(
        description="Lab1 Search Algorithms: BFS, DFS, A*"
    )
    p.add_argument('-i', '--input', required=True,
                   help='Path to map file (format: Section 4.1).')
    p.add_argument('-a', '--algo', default='bfs',
                   choices=['bfs', 'dfs', 'astar'],
                   help='Algorithm: bfs | dfs | astar (default: bfs)')
    args = p.parse_args()


    grid, start_state, target_state, target_irrel = parse_map_file(args.input)
    problem = Problem(grid, start_state, target_state, target_irrel)

    if args.algo == "bfs":
        res = bfs(problem)
        print_trace("bfs", res)
    elif args.algo == "dfs":
        res = dfs(problem)
        print_trace("dfs", res)
    elif args.algo == "astar":
        res = astar(problem)
        print_trace("astar", res)
    else:
        print("Unknown algorithm:", args.algo, file=sys.stderr)

if __name__ == "__main__":
    main()

