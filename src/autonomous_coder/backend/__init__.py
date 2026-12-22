"""FastAPI backend service for the Autonomous AI Coding Agent."""

from .app import TaskManager, app, create_app

__all__ = ["TaskManager", "app", "create_app"]
