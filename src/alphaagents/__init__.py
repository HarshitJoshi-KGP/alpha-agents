"""AlphaAgents: multi-agent LLM framework for equity research."""

from .llm import AnthropicClient, MockLLM, OpenAIClient, make_client
from .pipeline import AlphaAgentsPipeline
from .schema import Recommendation, Stance

__all__ = [
    "AlphaAgentsPipeline",
    "MockLLM",
    "AnthropicClient",
    "OpenAIClient",
    "make_client",
    "Recommendation",
    "Stance",
]
