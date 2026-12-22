from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .schema import Stance


def agreement(stances: list[Stance]) -> float:
    """Fraction of agents holding the most common rating."""
    return Counter(s.rating for s in stances).most_common(1)[0][1] / len(stances)


@dataclass
class DebateResult:
    rounds: list  # list[list[Stance]]
    converged: bool

    @property
    def final(self) -> list[Stance]:
        return self.rounds[-1]


def run_debate(
    agents,
    ctx,
    max_rounds: int = 3,
    min_agreement: float = 0.8,
    eps: float = 0.05,
) -> DebateResult:
    """Structured multi-round debate.

    Round 1: every analyst forms an independent view.
    Round r>=2: every analyst sees the OTHER analysts' previous-round stances and may revise
    (all revisions in a round use the same snapshot, so order does not matter).
    Stops once agreement >= min_agreement AND no score moved more than eps in the last round,
    or after max_rounds. With max_rounds >= 2 at least one revision round runs.
    """
    current = [a.analyze(ctx, round_no=1) for a in agents]
    rounds = [current]
    converged = False
    for r in range(2, max_rounds + 1):
        nxt = []
        for a, mine in zip(agents, current):
            peers = [s for s in current if s.agent != mine.agent]
            nxt.append(a.analyze(ctx, peers=peers, previous=mine, round_no=r))
        shift = max(abs(n.score - c.score) for n, c in zip(nxt, current))
        rounds.append(nxt)
        current = nxt
        if agreement(current) >= min_agreement and shift <= eps:
            converged = True
            break
    return DebateResult(rounds, converged)
