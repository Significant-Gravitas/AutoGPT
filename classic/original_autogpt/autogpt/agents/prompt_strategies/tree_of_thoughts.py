"""Tree of Thoughts (ToT) Prompt Strategy.

This strategy implements the Tree of Thoughts pattern from research including:
- Tree of Thoughts: Deliberate Problem Solving (arxiv.org/abs/2305.10601)
- ToTRL: Unlock Tree-of-Thought via Puzzles (arxiv.org/abs/2505.12717)
- Tree of Uncertain Thoughts (arxiv.org/abs/2309.07694)

Key benefits:
- Frames problem solving as a search among several approaches
- Self-evaluates the approaches to decide which one to follow
- Enables backtracking when an approach fails

Pattern:
1. GENERATE: List several approaches to the task, and score each one (0-10)
2. EXECUTE: Carry out the most promising approach, action by action
3. BACKTRACK: If it keeps failing, go on with the next best approach. When none is
   left, generate new ones, knowing what did not work.
"""

from __future__ import annotations

import re
from logging import Logger
from typing import Optional

from pydantic import BaseModel, Field

from forge.config.ai_directives import AIDirectives
from forge.config.ai_profile import AIProfile
from forge.llm.prompting import ChatPrompt, LanguageModelClassification
from forge.llm.providers.schema import (
    AssistantChatMessage,
    ChatMessage,
    CompletionModelFunction,
)
from forge.models.action import ActionProposal, ActionResult
from forge.models.config import UserConfigurable
from forge.models.utils import ModelWithSummary
from forge.utils.exceptions import InvalidAgentResponseError

from .base import (
    FREE_FORMAT_INSTRUCTION,
    BaseMultiStepPromptStrategy,
    BasePromptStrategyConfiguration,
    get_response_format,
    read_numbered_list,
    read_reply,
)

SCORE_PATTERN = re.compile(
    r"[^\w\[(]{0,9}[\[(](?:score\W{0,3})?(\d+(?:\.\d+)?)(?: ?/ ?10)?[\])]"
    # What can be around it, but not how the description starts, as in "./run.sh"
    r"\*{0,3}(?: {0,3}(?::\*{0,3}|[-–—](?= ))|\.$)?",
    re.IGNORECASE,
)


class Approach(BaseModel):
    """A branch of the tree: one way to go about the task."""

    description: str
    score: float = Field(description="How likely this is to work (0-10)")
    failures: int = Field(default=0, description="Failed actions in a row")
    last_error: str = ""

    @classmethod
    def from_text(cls, text: str) -> Approach:
        """Read an approach like "[8] Do this", or with the score at the end."""
        text = text.split("\n")[0]
        score = SCORE_PATTERN.search(text)
        return cls(
            description=SCORE_PATTERN.sub(" ", text, count=1).strip(" *"),
            score=min(float(score[1]), 10) if score else 5,
        )


class ToTThoughts(ModelWithSummary):
    """Thoughts model for Tree of Thoughts strategy."""

    current_path: list[str] = Field(
        default_factory=list,
        description="The reasoning path taken to reach this point",
    )
    alternatives_considered: int = Field(
        default=0,
        description="Number of alternative paths explored",
    )
    reasoning: str = Field(description="Current reasoning at this node")
    evaluation: str = Field(description="Self-evaluation of this reasoning path")
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in this path (0-1)",
    )

    def summary(self) -> str:
        return self.reasoning


class ToTActionProposal(ActionProposal):
    """Action proposal for Tree of Thoughts strategy.

    Note: the approaches are stored in strategy state, not in the proposal.
    """

    thoughts: ToTThoughts  # type: ignore[assignment]


class ToTPromptConfiguration(BasePromptStrategyConfiguration):
    """Configuration for Tree of Thoughts strategy."""

    DEFAULT_GENERATE_INSTRUCTION: str = (
        "List {branching_factor} distinct approaches to the task that you can carry "
        "out with your commands. Give each one a score from 0 to 10 for how likely it "
        "is to work.\n\n"
        "{failed_approaches}"
        "Write one line for each approach:\n"
        "1. [score] description\n"
        "2. [score] description\n"
        "...\n\n"
        "Reply with only this list, and don't invoke any command yet. "
        "You will carry out the most promising approach after that."
    )

    DEFAULT_EXECUTE_INSTRUCTION: str = (
        "You are carrying out this approach: {approach}\n\n"
        "{failed_approaches}"
        "Invoke the next command that it takes. If the task is complete, finish."
    )

    generate_instruction: str = UserConfigurable(default=DEFAULT_GENERATE_INSTRUCTION)
    execute_instruction: str = UserConfigurable(default=DEFAULT_EXECUTE_INSTRUCTION)
    branching_factor: int = UserConfigurable(default=3)
    max_failures: int = UserConfigurable(default=3)
    """Give up an approach after this many failed actions in a row."""
    min_score_threshold: float = UserConfigurable(default=5.0)
    """Think of new approaches rather than fall back to one with a lower score."""


class TreeOfThoughtsPromptStrategy(BaseMultiStepPromptStrategy):
    """Tree of Thoughts prompt strategy implementation.

    Implements deliberate problem solving through search among approaches.
    """

    default_configuration: ToTPromptConfiguration = ToTPromptConfiguration()

    def __init__(
        self,
        configuration: ToTPromptConfiguration,
        logger: Logger,
    ):
        super().__init__(configuration, logger)
        self.config: ToTPromptConfiguration = configuration
        self.reset()

    @property
    def llm_classification(self) -> LanguageModelClassification:
        # ToT requires the smarter model for reasoning quality
        return LanguageModelClassification.SMART_MODEL

    def reset(self) -> None:
        """Reset the strategy for a new task."""
        self.current_approach: Optional[Approach] = None
        """The approach to carry out. If there is none, the next reply lists some."""
        self.untried_approaches: list[Approach] = []
        self.failed_approaches: list[Approach] = []

    def build_prompt(
        self,
        *,
        messages: list[ChatMessage],
        task: str,
        ai_profile: AIProfile,
        ai_directives: AIDirectives,
        commands: list[CompletionModelFunction],
        include_os_info: bool,
        **extras,
    ) -> ChatPrompt:
        """Build the prompt to carry out an approach, or to generate some."""
        if self.current_approach:
            response_format, response_prefill = get_response_format(
                ToTActionProposal, self.config.asks_for_thoughts
            )
            instruction = self.config.execute_instruction.format(
                approach=self.current_approach.description,
                failed_approaches=self._describe_failures(),
            )
        else:
            response_format, response_prefill = FREE_FORMAT_INSTRUCTION, ""
            instruction = self.config.generate_instruction.format(
                branching_factor=self.config.branching_factor,
                failed_approaches=self._describe_failures(),
            )

        system_prompt_parts = [
            *self.generate_intro_prompt(ai_profile),
            *(self.generate_os_info() if include_os_info else []),
            self.build_body(ai_directives, commands),
            "## Tree of Thoughts Mode\n"
            "You solve problems by comparing several approaches. You follow the most "
            "promising one, and try another if it keeps failing.",
            f"## RESPONSE FORMAT\n{response_format}",
        ]
        return ChatPrompt(
            messages=[
                ChatMessage.system("\n\n".join(system_prompt_parts)),
                ChatMessage.user(f'Task: """{task}"""'),
                *messages,
                ChatMessage.user(instruction),
            ],
            prefill_response=response_prefill if self.config.use_prefill else "",
            functions=commands,
        )

    def _describe_failures(self) -> str:
        """Describe the approaches that failed, as a paragraph for a prompt."""
        if not self.failed_approaches:
            return ""
        failures = "\n".join(
            f"- {approach.description} (last error: {approach.last_error[:300]})"
            for approach in self.failed_approaches
        )
        return f"These approaches did not work:\n{failures}\n\n"

    def parse_response_content(
        self,
        response: AssistantChatMessage,
    ) -> Optional[ToTActionProposal]:
        """Parse the LLM response. Lists of approaches usually come without action."""
        self.logger.debug(f"LLM response content:\n{response.content}")

        if not self.current_approach:
            approaches = read_numbered_list(response.content)
            if approaches:
                self._follow_best_of([Approach.from_text(text) for text in approaches])
            if not response.tool_calls:
                if not approaches:
                    raise InvalidAgentResponseError(
                        "The reply has no approaches. Write them as a numbered list."
                    )
                return None

        parsed_response = ToTActionProposal.model_validate(
            read_reply(response, ToTThoughts)
        )
        parsed_response.raw_message = response.model_copy()
        return parsed_response

    def record_execution(self, proposal: ActionProposal, result: ActionResult) -> None:
        """Backtrack if the current approach keeps failing."""
        approach = self.current_approach
        if not approach:
            return
        if result.status == "success":
            approach.failures = 0
            return

        approach.failures += 1
        approach.last_error = str(result)
        if approach.failures >= self.config.max_failures:
            self.logger.info(f"Giving up this approach: {approach.description}")
            self.failed_approaches.append(approach)
            self._follow_best_of(
                [
                    other
                    for other in self.untried_approaches
                    if other.score >= self.config.min_score_threshold
                ]
            )

    def _follow_best_of(self, approaches: list[Approach]) -> None:
        """Go on with the most promising of these approaches, and keep the others."""
        ranked = sorted(approaches, key=lambda approach: approach.score, reverse=True)
        self.current_approach = ranked[0] if ranked else None
        self.untried_approaches = ranked[1:]
        if self.current_approach:
            self.logger.info(
                f"Following this approach: {self.current_approach.description} "
                f"(score: {self.current_approach.score:g} of 10)"
            )
