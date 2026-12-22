"""Specialized agents for planning, coding, testing, debugging, optimizing, reviewing, and explaining."""

from .base import BaseAgent, strip_code_fences
from .coder import CodingAgent
from .debugger import DebuggingAgent
from .explainer import ExplanationAgent
from .optimizer import OptimizationAgent
from .planner import PlannerAgent
from .reviewer import CodeReviewerAgent
from .tester import TestingAgent

__all__ = [
    "BaseAgent",
    "CodeReviewerAgent",
    "CodingAgent",
    "DebuggingAgent",
    "ExplanationAgent",
    "OptimizationAgent",
    "PlannerAgent",
    "TestingAgent",
    "strip_code_fences",
]
