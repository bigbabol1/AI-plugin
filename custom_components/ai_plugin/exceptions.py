"""Exceptions for AI Plugin."""


class AIPluginError(Exception):
    """Base exception for AI Plugin."""


class CannotConnect(AIPluginError):
    """Raised when the provider URL is unreachable."""


class InvalidAuth(AIPluginError):
    """Raised when the API key is rejected (401/403)."""


class OrchestratorError(AIPluginError):
    """Raised by the Orchestrator for any LLM-level failure.

    conversation.py catches this and returns a graceful ConversationResult.
    ai_task.py (Week 3) catches this and re-raises as HomeAssistantError.
    """


class BackendUnreachable(OrchestratorError):
    """The model server could not be reached or did not answer in time.

    ``nothing_done`` is set by the orchestrator when the failing call was the
    turn's first and no tool had run, so the turn can safely be handed to
    another agent without repeating an action.
    """

    nothing_done: bool = False


class WarmUpRefused(OrchestratorError):
    """The server refused a prompt warm-up in a way that will not change
    (HTTP 400, 401, 403, 404, 405 or 422). The warm-up stops until the
    agent is set up again. Carries only the status code."""

    def __init__(self, status: int) -> None:
        super().__init__(f"warm-up refused (HTTP {status})")
        self.status = status


class TurnOverheard(Exception):  # noqa: N818 — a decision, not an error
    """A short voice turn read like talk in the room, and the model found
    nothing to do with it. The turn was taken back out of the history; the
    caller says nothing. Not an OrchestratorError: nothing failed."""
