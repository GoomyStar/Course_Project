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
QUICK = False               # True = fewer games per pairing (fast smoke test)
GAMES_PER_SIDE = 2 if QUICK else 10     # comparison 1: games with the hybrid as player 0, then as player 1


# Comparison 1 problems (TicTacToe is not part of this comparison either) and its output file
MINIMAX_VS_ADAPTIVE_PROBLEMS = ['ConnectFour', 'Mancala', 'Wallz']
MINIMAX_VS_ADAPTIVE_CSV = "minimax_vs_adaptive_results.csv"


def copyAQL(aql, seed):
  '''A fresh copy of a trained AQL agent (same learned weights) with its own random seed, so
  every game breaks ties differently but the whole run can be repeated exactly.'''
  return alg.AQL(featureSet=aql.featureSet, weights=aql.weights, seed=seed)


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
    print("\n=== AdaptiveAQL vs Minimax ===")
    rows1 = []
    for name in MINIMAX_VS_ADAPTIVE_PROBLEMS:
      factory, episodes, cap = PROBLEMS[name]
      aql = trainAQL(factory, episodes=episodes)
      wins = 0
      losses = 0
      draws = 0
      helpers = {'aql': 0, 'minimax': 0, 'greedy': 0}
      statsH = [0, 0.0, 0]          # hybrid: moves, seconds, nodes
      statsM = [0, 0.0, 0]          # Minimax opponent
      for side in (0, 1):
        for g in range(GAMES_PER_SIDE):
          gameSeed = 1000 * side + g          # different for every game, same on every run
          hybrid = alg.AdaptiveAQLAgent(copyAQL(aql, 2 * gameSeed),
                                        minimax=alg.MinimaxAgent(depth=3, featureSet=aql.featureSet, seed=2 * gameSeed))
          opponent = alg.MinimaxAgent(depth=3, seed=2 * gameSeed + 1)
          players = [hybrid, opponent]
          if side == 1:
            players = [opponent, hybrid]
          outcome = playGame(factory, players[0], players[1], cap)
          if outcome == -1:
            draws += 1
          elif outcome == side:
            wins += 1
          else:
            losses += 1
          for k in helpers:
            helpers[k] += hybrid.helperCounts[k]
          for agent, st in ((hybrid, statsH), (opponent, statsM)):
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
