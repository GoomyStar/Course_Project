'''
This file will contain code for performing your comparisons. It should perform (or have a setting that lets us perform) ***ALL*** your comparisons when run.
We recommend adding the ability to run a subset of the comparisons for testing purposes (as illustrated below).
'''
import csv
import problems as prb
import algorithms as alg


def trainAQL(problemFactory, featureSet='shared', episodes=300, seed=0):
  agent = alg.AQL(featureSet=featureSet, seed=seed)
  agent.train(problemFactory, episodes=episodes)
  return agent


# settings:
PROBLEMS = {
  'TicTacToe':   (lambda: prb.TicTacToe(),                          300, None),
  'ConnectFour': (lambda: prb.ConnectFour(),                        500, None),
  'Mancala':     (lambda: prb.Mancala(),                            1000, None),
  'Wallz':       (lambda: prb.Wallz(size=5, walls=3, maxPlies=60),   200, None),
}

compsToRun = [0, 1]
QUICK = False                           # True = fewer games per pairing (fast smoke test)
GAMES_PER_SIDE = 2 if QUICK else 10     # comparison 1: games with Adaptive AQL as player 0, then as player 1
GAMES_PER_SEAT = 2 if QUICK else 5      # comparison 2: games per pairing in EACH seat
CSV_FILE = "comparison_results.csv"


# Comparison 2 problems (TicTacToe is not part of this comparison)
ROUND_ROBIN_PROBLEMS = ['ConnectFour', 'Mancala', 'Wallz']

# Comparison 1 problems (TicTacToe is not part of this comparison either) and its output file
MINIMAX_VS_ADAPTIVE_PROBLEMS = ['ConnectFour', 'Mancala', 'Wallz']
MINIMAX_VS_ADAPTIVE_CSV = "minimax_vs_adaptive_results.csv"


def copyAQL(aql, seed):
  '''A fresh copy of the trained AQL learning component (same learned weights) with its own random seed, so
  every game breaks ties differently but the whole run can be repeated exactly.'''
  return alg.AQL(featureSet=aql.featureSet, weights=aql.weights, seed=seed)


def makeAgents(aql):
  '''name -> function that builds a fresh agent (so stats start at zero for every game).'''
  return {
    'Minimax(d2)':      lambda: alg.MinimaxAgent(depth=2, alphaBeta=False),
    'AlphaBeta(d3)':    lambda: alg.MinimaxAgent(depth=3),
    'GreedyBestFirst':  lambda: alg.GreedyBestFirstAgent(nodeBudget=200),
    'AdaptiveAQL':      lambda: alg.AdaptiveAQLAgent(
                            copyAQL(aql, seed=1),
                            minimax=alg.MinimaxAgent(depth=3, featureSet=aql.featureSet, seed=2)),
  }


def roundRobin():
  '''Every pair of agents plays GAMES_PER_SEAT games in each seat, on every problem. Results
  are printed and written to CSV_FILE.'''
  rows = []
  for name in ROUND_ROBIN_PROBLEMS:
    factory, episodes, cap = PROBLEMS[name]
    aql = trainAQL(factory, episodes=episodes)
    agents = makeAgents(aql)
    names = list(agents.keys())
    print(f"\n--- {name} (Adaptive AQL trained for {episodes} episodes) ---")
    for i in range(len(names)):
      for j in range(i + 1, len(names)):
        a = names[i]
        b = names[j]
        winsA = 0
        winsB = 0
        draws = 0
        statsA = [0, 0.0, 0]          # moves, seconds, nodes
        statsB = [0, 0.0, 0]
        for seat in (0, 1):
          for g in range(GAMES_PER_SEAT):
            agentA = agents[a]()
            agentB = agents[b]()
            players = [agentA, agentB]
            if seat == 1:
              players = [agentB, agentA]
            outcome = playGame(factory, players[0], players[1], cap)
            if outcome == -1:
              draws += 1
            elif players[outcome] is agentA:
              winsA += 1
            else:
              winsB += 1
            for agent, st in ((agentA, statsA), (agentB, statsB)):
              st[0] += agent.moves
              st[1] += agent.totalTime
              st[2] += getattr(agent, 'totalNodes', 0)
        games = 2 * GAMES_PER_SEAT
        row = {
          'problem': name, 'agentA': a, 'agentB': b, 'games': games,
          'winsA': winsA, 'winsB': winsB, 'draws': draws,
          'secPerMoveA': statsA[1] / max(1, statsA[0]), 'secPerMoveB': statsB[1] / max(1, statsB[0]),
          'nodesPerMoveA': statsA[2] / max(1, statsA[0]), 'nodesPerMoveB': statsB[2] / max(1, statsB[0]),
        }
        rows.append(row)
        print(f"{a} vs {b}: {winsA}-{winsB}-{draws} (A wins - B wins - draws)")
  with open(CSV_FILE, 'w', newline='') as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
  print(f"\nWrote {len(rows)} rows to {CSV_FILE}")


def playGame(factory, p0, p1, maxMoves=None):
  game = prb.Game(factory(), p0, p1, False, maxMoves)
  return game.playGame()


if __name__ == "__main__":
  if 0 in compsToRun:
    winsZero = 0
    winsOne = 0
    draws = 0

    for i in range(100):
      compGame = prb.Game(prb.TicTacToe(), alg.RandomAgent(), alg.RandomAgent(), False)
      outcome = compGame.playGame()
      if outcome == 0:
        winsZero += 1
      if outcome == 1:
        winsOne += 1
      if outcome == -1:
        draws += 1

    print(f"P0 Wins: {winsZero}\nP1 Wins: {winsOne}\nDraws: {draws}")

  if 1 in compsToRun:
    print("\n=== Adaptive AQL vs Minimax (depth 3) ===")
    rows1 = []
    for name in MINIMAX_VS_ADAPTIVE_PROBLEMS:
      factory, episodes, cap = PROBLEMS[name]
      aql = trainAQL(factory, episodes=episodes)
      wins = 0
      losses = 0
      draws = 0
      helpers = {'aql': 0, 'minimax': 0, 'greedy': 0}
      statsH = [0, 0.0, 0]          # Adaptive AQL: moves, seconds, nodes
      statsM = [0, 0.0, 0]          # Minimax opponent
      for side in (0, 1):
        for g in range(GAMES_PER_SIDE):
          gameSeed = 1000 * side + g          # different for every game, same on every run
          adaptive = alg.AdaptiveAQLAgent(copyAQL(aql, 2 * gameSeed),
                                          minimax=alg.MinimaxAgent(depth=3, featureSet=aql.featureSet, seed=2 * gameSeed))
          opponent = alg.MinimaxAgent(depth=3, seed=2 * gameSeed + 1)
          players = [adaptive, opponent]
          if side == 1:
            players = [opponent, adaptive]
          outcome = playGame(factory, players[0], players[1], cap)
          if outcome == -1:
            draws += 1
          elif outcome == side:
            wins += 1
          else:
            losses += 1
          for k in helpers:
            helpers[k] += adaptive.helperCounts[k]
          for agent, st in ((adaptive, statsH), (opponent, statsM)):
            st[0] += agent.moves
            st[1] += agent.totalTime
            st[2] += agent.totalNodes
      print(f"{name}: AdaptiveAQL wins {wins}, losses {losses}, draws {draws}; "
            f"helper use {helpers}")
      rows1.append({
        'problem': name, 'games': 2 * GAMES_PER_SIDE,
        'adaptiveWins': wins, 'minimaxWins': losses, 'draws': draws,
        'helperAQL': helpers['aql'], 'helperMinimax': helpers['minimax'], 'helperGreedy': helpers['greedy'],
        'secPerMoveAdaptive': statsH[1] / max(1, statsH[0]), 'secPerMoveMinimax': statsM[1] / max(1, statsM[0]),
        'nodesPerMoveAdaptive': statsH[2] / max(1, statsH[0]), 'nodesPerMoveMinimax': statsM[2] / max(1, statsM[0]),
      })
    with open(MINIMAX_VS_ADAPTIVE_CSV, 'w', newline='') as fh:
      writer = csv.DictWriter(fh, fieldnames=list(rows1[0].keys()))
      writer.writeheader()
      writer.writerows(rows1)
    print(f"Wrote {len(rows1)} rows to {MINIMAX_VS_ADAPTIVE_CSV}")

  if 2 in compsToRun:
    print("\n=== Round robin: every agent vs every other agent ===")
    roundRobin()
