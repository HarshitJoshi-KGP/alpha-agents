from __future__ import annotations

from dataclasses import dataclass, field

RATINGS = ("SELL", "HOLD", "BUY")


def score_to_rating(score: float, buy: float = 0.25, sell: float = -0.25) -> str:
    return "BUY" if score >= buy else "SELL" if score <= sell else "HOLD"


@dataclass
class Stance:
    agent: str
    rating: str
    score: float  # -1 (strong sell) .. +1 (strong buy); the source of truth for `rating`
    confidence: float  # 0..1
    rationale: str
    evidence: list = field(default_factory=list)
    round: int = 1
    fallback: bool = False  # True if the LLM reply was unusable and the quant signal was used


@dataclass
class Recommendation:
    ticker: str
    as_of: str
    rating: str
    score: float
    confidence: float
    agreement: float
    converged: bool
    rounds_used: int
    explanation: str
    stances: list
    transcript: list  # list[list[Stance]], one entry per debate round

    def to_markdown(self) -> str:
        lines = [
            f"# {self.ticker}: {self.rating}  (as of {self.as_of})",
            f"score {self.score:+.2f} | confidence {self.confidence:.0%} | agreement {self.agreement:.0%} "
            f"| {self.rounds_used} round(s), {'converged' if self.converged else 'did not converge'}",
            "",
            self.explanation,
            "",
            "## Debate transcript",
        ]
        for r, stances in enumerate(self.transcript, 1):
            lines.append(f"\n**Round {r}**")
            for s in stances:
                flag = " [fallback]" if s.fallback else ""
                lines.append(f"- {s.agent}: {s.rating} ({s.score:+.2f}, conf {s.confidence:.2f}){flag}")
        return "\n".join(lines)
