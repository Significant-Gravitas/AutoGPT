"""ReWOO (Reasoning Without Observation) Prompt Strategy.

This strategy implements the ReWOO pattern from the paper:
"ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models"
(https://arxiv.org/abs/2305.18323)

Key benefits:
- 5x token efficiency compared to ReAct
- Generates complete plan upfront, then executes all tools
- Robust under tool-failure scenarios
- Enables parallel tool execution

Pattern:
1. PLAN: Generate full reasoning plan with placeholder variables (#E1, #E2, etc.)
2. EXECUTE: Run all tools (potentially in parallel)
3. SYNTHESIZE: Combine tool results with plan to generate final response
"""

from __future__ import annotations

import json
import re
from enum import Enum
from logging import Logger
from typing import Any, Optional
from uuid import uuid4

from pydantic import Field

from forge.config.ai_directives import AIDirectives
from forge.config.ai_profile import AIProfile
from forge.llm.prompting import ChatPrompt, LanguageModelClassification
from forge.llm.providers.schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    ChatMessage,
    CompletionModelFunction,
)
from forge.models.action import ActionProposal, ActionResult
from forge.models.config import UserConfigurable
from forge.models.utils import ModelWithSummary
from forge.utils.exceptions import InvalidAgentResponseError

from .base import (
    BaseMultiStepPromptStrategy,
    BasePromptStrategyConfiguration,
    PlannedStep,
    WorkerExecution,
    get_response_format,
    read_reply,
)
from .call_arguments import parse_arguments

VARIABLE_PATTERN = re.compile(r"#E\d+(?![0-9A-Za-z])")
"""Placeholder for the result of a step. The color code #E1D5C3 is not one."""

STEP_PATTERN = re.compile(
    r"Plan:\W*((?:(?!Plan:).)+?)\n[^\w#]*(#E\d+)\s*=\s*(\w+)\s*([(\[])", re.DOTALL
)
"""The part of a planned step before its arguments"""


class ReWOOPhase(str, Enum):
    """Current phase of the ReWOO execution."""

    PLANNING = "planning"
    EXECUTING = "executing"
    SYNTHESIZING = "synthesizing"


class UseCachedActionException(Exception):
    """Raised during EXECUTING phase to signal that cached action should be used.

    ReWOO pre-plans all actions during PLANNING phase, so EXECUTING phase
    should retrieve actions from the cached plan rather than making LLM calls.
    This exception allows the agent to skip the LLM call and use the pre-planned action.
    """

    def __init__(self, action_proposal: "ReWOOActionProposal"):
        self.action_proposal = action_proposal
        super().__init__("Use cached action from ReWOO plan")


class ReWOOThoughts(ModelWithSummary):
    """Unified thoughts model for ReWOO strategy.

    Works for both planning and synthesis phases with optional fields.
    """

    observations: str = Field(
        description="Relevant observations from context or results"
    )
    reasoning: str = Field(
        default="", description="Reasoning about the task or analysis of results"
    )
    plan: list[str] = Field(
        default_factory=list, description="Planned steps or conclusions"
    )

    def summary(self) -> str:
        return self.reasoning if self.reasoning else self.observations


class ReWOOPlan(ModelWithSummary):
    """A complete ReWOO plan with multiple steps."""

    steps: list[PlannedStep] = Field(default_factory=list)
    current_step_index: int = Field(default=0)
    execution_results: dict[str, str] = Field(default_factory=dict)

    # Worker execution tracking (per ReWOO paper)
    worker_executions: list[WorkerExecution] = Field(default_factory=list)

    def summary(self) -> str:
        return f"Plan with {len(self.steps)} steps, {self.current_step_index} completed"

    def get_next_step(self) -> Optional[PlannedStep]:
        """Get the next step to execute. Skips steps that can't be executed."""
        while self.current_step_index < len(self.steps):
            step = self.steps[self.current_step_index]
            if step.status != "failed":
                return step
            self.current_step_index += 1
        return None

    def get_executable_steps(self) -> list[PlannedStep]:
        """Get all steps that can be executed (dependencies satisfied)."""
        executable = []
        for step in self.steps:
            if step.status != "pending":
                continue
            # Check if all dependencies are satisfied
            deps_satisfied = all(
                dep in self.execution_results for dep in step.depends_on
            )
            if deps_satisfied:
                executable.append(step)
        return executable

    def mark_step_complete(self, variable_name: str, result: str) -> None:
        """Mark a step as complete with its result."""
        self.execution_results[variable_name] = result
        for step in self.steps:
            if step.variable_name == variable_name:
                step.status = "completed"
                step.result = result
                break
        self.current_step_index += 1

    def mark_step_failed(self, error: str) -> None:
        """Mark the current step as failed, and the steps that need its result."""
        failed_step, *later_steps = self.steps[self.current_step_index :]
        failed_step.status = "failed"
        failed_step.result = error
        missing = {failed_step.variable_name}
        for step in later_steps:
            if needed := missing.intersection(step.depends_on):
                step.status = "failed"
                step.result = (
                    f"Not executed, because there is no {', '.join(sorted(needed))}"
                )
                missing.add(step.variable_name)

    def record_worker_execution(
        self,
        step: PlannedStep,
        substituted_args: dict[str, Any],
        output: str,
        error: Optional[str] = None,
    ) -> None:
        """Record a Worker module execution (per ReWOO paper).

        Args:
            step: The planned step that was executed
            substituted_args: Arguments after variable substitution
            output: Raw output from tool execution
            error: Error message if execution failed
        """
        execution = WorkerExecution(
            step=step,
            input_substituted=substituted_args,
            raw_output=output,
            error=error,
        )
        self.worker_executions.append(execution)

    def substitute_variables(self, value: Any) -> Any:
        """Substitute variable placeholders with actual results, also in containers."""
        if isinstance(value, str):
            return VARIABLE_PATTERN.sub(
                lambda match: self.execution_results.get(match[0], match[0]), value
            )
        if isinstance(value, list):
            return [self.substitute_variables(item) for item in value]
        if isinstance(value, dict):
            return {key: self.substitute_variables(v) for key, v in value.items()}
        return value

    def all_complete(self) -> bool:
        """Check if all steps are complete."""
        return all(step.status == "completed" for step in self.steps)


class ReWOOActionProposal(ActionProposal):
    """Action proposal for ReWOO strategy.

    Can represent either a single action from the plan or the full plan.
    Note: plan, phase, is_synthesis are stored in strategy state, not in the proposal.
    """

    thoughts: ReWOOThoughts  # type: ignore[assignment]


class ReWOOPromptConfiguration(BasePromptStrategyConfiguration):
    """Configuration for ReWOO prompt strategy."""

    DEFAULT_PLANNER_INSTRUCTION: str = (
        "Create a complete plan to FULLY ACCOMPLISH the task. Your plan must include "
        "all steps needed to produce the final deliverable - not just exploration.\n\n"
        "IMPORTANT:\n"
        "- Do NOT end with exploration, research, or todo/planning steps\n"
        "- Your plan must result in the actual task being COMPLETE\n"
        "- Include steps that create/modify files, write code, or produce output\n"
        "- The final steps should verify the task is done, not plan future work\n\n"
        "For each step:\n"
        "1. Say what it is for (Plan:)\n"
        "2. Specify the tool to use and its arguments\n"
        "3. Assign a variable name (#E1, #E2, etc.) to store the result\n"
        "4. Later steps can reference earlier results using variable names\n\n"
        "Format each step EXACTLY as:\n"
        "Plan: [What this step is for]\n"
        '#E1 = tool_name(arg1="value1", arg2="value2")\n'
        'Inside the quotes, write \\" for a quote and \\n for a line break.\n\n'
        "Example plan:\n"
        "Plan: First, I need to list the files to understand the structure.\n"
        '#E1 = list_folder(folder=".")\n'
        "Plan: Next, I will read the main file to understand its contents.\n"
        '#E2 = read_file(filename="main.py")\n'
        "Plan: Finally, I will write the solution to a new file.\n"
        '#E3 = write_file(filename="solution.txt", contents="The answer is 42")\n\n'
        "Now create your plan following this EXACT format."
    )

    # Paper-style planner instruction (uses bracket syntax like the original paper)
    DEFAULT_PAPER_PLANNER_INSTRUCTION: str = (
        "For the following task, make plans that can FULLY SOLVE the problem "
        "step by step. "
        "For each plan, indicate which external tool together with tool input to "
        "retrieve evidence. You can store the evidence into a variable #E[n] that "
        "can be called by later tools.\n\n"
        "IMPORTANT: Your plan must COMPLETE the task, not just explore or prepare. "
        "Do not end with research or planning steps - include all actions needed "
        "to produce the final deliverable.\n\n"
        "Tools can be one of the following:\n"
        "{available_tools}\n\n"
        "Format:\n"
        "Plan: [first action to take based on input question]\n"
        "#E1 = ToolName[tool input]\n"
        "Plan: [next action to take, based on result of #E1]\n"
        "#E2 = ToolName[tool input, possibly referencing #E1]\n"
        "...\n\n"
        "Begin! Describe your plans with rich details."
    )

    DEFAULT_SYNTHESIZER_INSTRUCTION: str = (
        "You have executed the following plan and received these results.\n"
        "Analyze the results and determine if the ORIGINAL TASK has been "
        "accomplished.\n\n"
        "Plan and Results:\n{plan_with_results}\n\n"
        "Original Task: {task}\n\n"
        "IMPORTANT: The task is only complete if you have PRODUCED THE DELIVERABLE "
        "(created/modified files, written code, generated output, etc). If you only "
        "explored or planned, the task is NOT complete.\n\n"
        "If the task is truly complete, call `finish` with your final answer. "
        "If the task is NOT complete (only explored/planned), you must call other "
        "commands to actually complete the work."
    )

    # Paper-style synthesizer instruction (Solver module from paper)
    DEFAULT_PAPER_SYNTHESIZER_INSTRUCTION: str = (
        "Solve the following task or problem. To assist you, we provide some "
        "plans and corresponding evidences that might be helpful. Notice that "
        "some of these information may contain noise, so you should use them "
        "with caution.\n\n"
        "Task: {task}\n\n"
        "Plans and Evidences:\n{plan_with_results}\n\n"
        "IMPORTANT: The task is only complete if you have PRODUCED THE DELIVERABLE. "
        "If you only explored or planned, call commands to complete the actual work. "
        "If the task is truly complete, call `finish` with your final answer."
    )

    planner_instruction: str = UserConfigurable(default=DEFAULT_PLANNER_INSTRUCTION)
    paper_planner_instruction: str = UserConfigurable(
        default=DEFAULT_PAPER_PLANNER_INSTRUCTION
    )
    synthesizer_instruction: str = UserConfigurable(
        default=DEFAULT_SYNTHESIZER_INSTRUCTION
    )
    paper_synthesizer_instruction: str = UserConfigurable(
        default=DEFAULT_PAPER_SYNTHESIZER_INSTRUCTION
    )
    max_plan_steps: int = UserConfigurable(default=10)
    allow_parallel_execution: bool = UserConfigurable(default=True)

    # Use paper-style bracket format (#E1 = Tool[arg]) vs function format
    use_paper_format: bool = UserConfigurable(default=False)


class ReWOOPromptStrategy(BaseMultiStepPromptStrategy):
    """ReWOO prompt strategy implementation.

    Implements the Reasoning Without Observation pattern for efficient
    multi-step task execution.
    """

    default_configuration: ReWOOPromptConfiguration = ReWOOPromptConfiguration()

    def __init__(
        self,
        configuration: ReWOOPromptConfiguration,
        logger: Logger,
    ):
        super().__init__(configuration, logger)
        self.config: ReWOOPromptConfiguration = configuration
        self.current_plan: Optional[ReWOOPlan] = None
        self.current_phase: ReWOOPhase = ReWOOPhase.PLANNING
        # Worker execution tracking
        self._pending_step: Optional[PlannedStep] = None
        self._pending_substituted_args: Optional[dict[str, Any]] = None

    @property
    def llm_classification(self) -> LanguageModelClassification:
        # ReWOO benefits from a smarter model for planning
        if self.current_phase == ReWOOPhase.PLANNING:
            return LanguageModelClassification.SMART_MODEL
        return LanguageModelClassification.FAST_MODEL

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
        """Build prompt based on current phase.

        Raises:
            UseCachedActionException: During EXECUTING phase, signals that
                the cached action from the plan should be used instead of
                making an LLM call. This is the core ReWOO optimization.
        """
        self.logger.info(
            f"ReWOO build_prompt: current_phase={self.current_phase.value}"
        )

        # EXECUTING phase: use pre-planned actions without LLM calls
        if self.current_phase == ReWOOPhase.EXECUTING:
            cached_action = self._get_cached_action_proposal()
            if cached_action:
                # current_plan is guaranteed to be set in EXECUTING phase
                assert self.current_plan is not None
                self.logger.debug(
                    f"ReWOO EXECUTING: Using cached action "
                    f"(step {self.current_plan.current_step_index + 1} "
                    f"of {len(self.current_plan.steps)})"
                )
                raise UseCachedActionException(cached_action)
            # No more steps - transition to SYNTHESIZING
            self.logger.info("ReWOO: All steps executed, transitioning to SYNTHESIZING")
            self.current_phase = ReWOOPhase.SYNTHESIZING

        if self.current_phase == ReWOOPhase.SYNTHESIZING:
            return self._build_synthesis_prompt(
                messages=messages,
                task=task,
                ai_profile=ai_profile,
                ai_directives=ai_directives,
                commands=commands,
                include_os_info=include_os_info,
            )
        else:  # PLANNING phase
            return self._build_planning_prompt(
                messages=messages,
                task=task,
                ai_profile=ai_profile,
                ai_directives=ai_directives,
                commands=commands,
                include_os_info=include_os_info,
            )

    def _build_planning_prompt(
        self,
        *,
        messages: list[ChatMessage],
        task: str,
        ai_profile: AIProfile,
        ai_directives: AIDirectives,
        commands: list[CompletionModelFunction],
        include_os_info: bool,
    ) -> ChatPrompt:
        """Build the planning phase prompt."""
        system_prompt, response_prefill = self._build_system_prompt(
            ai_profile=ai_profile,
            ai_directives=ai_directives,
            commands=commands,
            include_os_info=include_os_info,
            is_synthesis=False,
        )

        planning_msg = ChatMessage.user(
            f"{self.config.planner_instruction}\n\n" f'Your task:\n"""{task}"""'
        )

        return ChatPrompt(
            messages=[
                ChatMessage.system(system_prompt),
                *messages,
                planning_msg,
            ],
            prefill_response=response_prefill if self.config.use_prefill else "",
            functions=commands,
        )

    def _build_synthesis_prompt(
        self,
        *,
        messages: list[ChatMessage],
        task: str,
        ai_profile: AIProfile,
        ai_directives: AIDirectives,
        commands: list[CompletionModelFunction],
        include_os_info: bool,
    ) -> ChatPrompt:
        """Build the synthesis phase prompt."""
        system_prompt, response_prefill = self._build_system_prompt(
            ai_profile=ai_profile,
            ai_directives=ai_directives,
            commands=commands,
            include_os_info=include_os_info,
            is_synthesis=True,
        )

        # Format plan with results
        plan_with_results = self._format_plan_with_results()

        synthesis_instruction = self.config.synthesizer_instruction.format(
            plan_with_results=plan_with_results,
            task=task,
        )

        return ChatPrompt(
            messages=[
                ChatMessage.system(system_prompt),
                *messages,
                ChatMessage.user(synthesis_instruction),
            ],
            prefill_response=response_prefill if self.config.use_prefill else "",
            functions=commands,
        )

    def _build_system_prompt(
        self,
        ai_profile: AIProfile,
        ai_directives: AIDirectives,
        commands: list[CompletionModelFunction],
        include_os_info: bool,
        is_synthesis: bool,
    ) -> tuple[str, str]:
        """Build the system prompt."""
        # During planning, we want plan text format, not tool calls
        is_planning = not is_synthesis and self.current_phase == ReWOOPhase.PLANNING
        response_fmt_instruction, response_prefill = self._response_format_instruction(
            is_planning=is_planning
        )

        system_prompt_parts = (
            self.generate_intro_prompt(ai_profile)
            + (self.generate_os_info() if include_os_info else [])
            + [self.build_body(ai_directives, commands)]
            + [
                "## Your Task\n"
                "The user will specify a task for you to execute. "
                + (
                    "Create a complete multi-step plan before taking any action."
                    if not is_synthesis
                    else "Synthesize the results of your plan into a final response."
                )
            ]
            + ["## RESPONSE FORMAT\n" + response_fmt_instruction]
        )

        return (
            "\n\n".join(filter(None, system_prompt_parts)).strip("\n"),
            response_prefill,
        )

    def _response_format_instruction(
        self, is_planning: bool = False
    ) -> tuple[str, str]:
        """Generate response format instruction.

        Args:
            is_planning: If True, we're in PLANNING phase and want plan text,
                not tool calls.
        """
        if is_planning:
            # During planning, we want the plan in text format, not tool calls
            return (
                "Output your plan following the EXACT format specified in the "
                "instructions. Each step must have:\n"
                '- "Plan:" followed by what the step is for\n'
                '- `#E[n] = tool_name(arg1="value1", ...)` on the next line\n\n'
                "Do NOT call any tools directly - just write out the plan steps.",
                "",  # No prefill for planning
            )

        return get_response_format(ReWOOActionProposal, self.config.asks_for_thoughts)

    def _format_plan_with_results(self) -> str:
        """Format the plan with execution results for synthesis."""
        if not self.current_plan:
            return "No plan executed."

        lines = []
        for i, step in enumerate(self.current_plan.steps):
            lines.append(f"Step {i + 1}: {step.thought}")
            lines.append(f"  Tool: {step.tool_name}({json.dumps(step.tool_arguments)})")
            lines.append(f"  Variable: {step.variable_name}")
            if step.result:
                result_preview = (
                    step.result[:500] + "..." if len(step.result) > 500 else step.result
                )
                lines.append(f"  Result: {result_preview}")
            lines.append("")

        return "\n".join(lines)

    def parse_response_content(
        self,
        response: AssistantChatMessage,
    ) -> Optional[ReWOOActionProposal]:
        """Parse the LLM response. The actions of a plan come from build_prompt."""
        self.logger.debug(f"LLM response content:\n{response.content}")

        # During PLANNING, we expect plan text format, not JSON
        if self.current_phase == ReWOOPhase.PLANNING:
            if plan := self._extract_plan_from_response(response.content):
                self.current_plan = plan
                self.current_phase = ReWOOPhase.EXECUTING
                steps = "\n".join(f"{s.variable_name}: {s.thought}" for s in plan.steps)
                self.logger.info(f"The plan is:\n{steps}")
                return None
            if not response.tool_calls:
                raise InvalidAgentResponseError(
                    "The reply has no plan. Write each step like this:\n"
                    'Plan: [What this step is for]\n#E1 = tool_name(arg="value")'
                )
            self.logger.warning("ReWOO: The model acts without a plan")

        parsed_response = ReWOOActionProposal.model_validate(
            read_reply(response, ReWOOThoughts)
        )
        parsed_response.raw_message = response.model_copy()

        return parsed_response

    def _extract_plan_from_response(self, content: str) -> Optional[ReWOOPlan]:
        """Extract a structured plan from the LLM response.

        Supports two formats:
        1. Paper-style bracket format: #E1 = Tool[argument]
        2. Function-style parenthesis format: #E1 = tool(arg1="value1")
        """
        plan = ReWOOPlan()
        steps = list(STEP_PATTERN.finditer(content))
        ends = [step.start() for step in steps[1:]] + [len(content)]
        for step, end in zip(steps[: self.config.max_plan_steps], ends):
            thought, variable_name, tool_name, bracket = step.groups()
            args_str = content[step.end() : end]
            if bracket == "[":
                args_str = args_str.split("]")[0]
                tool_arguments = self._parse_bracket_arguments(args_str)
            else:
                tool_arguments = parse_arguments(args_str)

            plan.steps.append(
                PlannedStep(
                    thought=thought.strip(" *`\n"),
                    tool_name=tool_name,
                    tool_arguments=tool_arguments,
                    variable_name=variable_name,
                    # References to the results of other steps
                    depends_on=VARIABLE_PATTERN.findall(str(tool_arguments)),
                )
            )

        return plan if plan.steps else None

    def _parse_bracket_arguments(self, args_str: str) -> dict[str, Any]:
        """Parse paper-style bracket arguments: Tool[query, #E1].

        The bracket format from the paper uses simpler argument syntax:
        - Tool[search query]
        - Tool[#E1]
        - Tool[query, #E1]
        """
        args_str = args_str.strip()
        arguments: dict[str, Any] = {}

        # Empty arguments
        if not args_str:
            return arguments

        # Single variable reference
        if args_str.startswith("#E") and "," not in args_str:
            return {"input": args_str}

        # Check for key=value pairs first
        if "=" in args_str:
            # Mixed format: key=value pairs
            parts = [p.strip() for p in args_str.split(",")]
            for i, part in enumerate(parts):
                if "=" in part:
                    key, value = part.split("=", 1)
                    value = value.strip().strip("\"'")
                    arguments[key.strip()] = value
                else:
                    # Positional argument
                    arg_key = "query" if i == 0 else f"arg{i}"
                    arguments[arg_key] = part.strip().strip("\"'")
            return arguments

        # Simple format: comma-separated values
        if "," in args_str:
            parts = [p.strip() for p in args_str.split(",")]
            arguments["query"] = parts[0].strip("\"'")
            for i, part in enumerate(parts[1:], 1):
                arguments[f"arg{i}"] = part.strip().strip("\"'")
        else:
            # Single argument - treat as query
            arguments["query"] = args_str.strip("\"'")

        return arguments

    def get_next_action(self) -> Optional[AssistantFunctionCall]:
        """Get the next action to execute from the current plan."""
        if not self.current_plan:
            return None

        next_step = self.current_plan.get_next_step()
        if not next_step:
            return None

        # Substitute any variable references in arguments
        substituted_args = self.current_plan.substitute_variables(
            next_step.tool_arguments
        )

        # Store the substituted args for worker execution tracking
        self._pending_substituted_args = substituted_args
        self._pending_step = next_step

        return AssistantFunctionCall(
            name=next_step.tool_name,
            arguments=substituted_args,
        )

    def _get_cached_action_proposal(self) -> Optional["ReWOOActionProposal"]:
        """Get the next action from the cached plan as a full ActionProposal.

        This wraps get_next_action() to return a complete ReWOOActionProposal
        that can be used directly by the agent without making an LLM call.

        Returns:
            ReWOOActionProposal if there's a next step in the plan, None if complete.
        """
        from forge.llm.providers.schema import AssistantToolCall

        if not self.current_plan:
            return None

        next_action = self.get_next_action()  # Returns AssistantFunctionCall
        if not next_action:
            return None

        # Get the current step for context
        current_step = self.current_plan.get_next_step()

        # Build plan summary for thoughts
        remaining_steps = self.current_plan.steps[
            self.current_plan.current_step_index :
        ]
        plan_summary = [
            f"Step {i + 1}: {s.thought}" for i, s in enumerate(remaining_steps)
        ]

        # Create thoughts with plan context
        thoughts = ReWOOThoughts(
            observations=(
                f"Executing step {self.current_plan.current_step_index + 1} "
                f"of {len(self.current_plan.steps)} from pre-computed ReWOO plan"
            ),
            reasoning=(
                current_step.thought if current_step else "Executing planned step"
            ),
            plan=plan_summary[:5],  # Limit to 5 steps for brevity
        )

        # Create a synthetic raw message for action history compatibility
        raw_message = AssistantChatMessage(
            content=f"[ReWOO EXECUTING] Planned action: {next_action.name}",
            tool_calls=[
                AssistantToolCall(
                    # Plans for several tasks can end up in the same prompt
                    id=f"rewoo_{uuid4().hex}",
                    type="function",
                    function=next_action,
                )
            ],
        )

        return ReWOOActionProposal(
            thoughts=thoughts,
            use_tool=next_action,
            raw_message=raw_message,
        )

    def record_execution(self, proposal: ActionProposal, result: ActionResult) -> None:
        """Record what came of a step of the plan (Worker module output)."""
        if not self.current_plan or self.current_phase != ReWOOPhase.EXECUTING:
            return
        if not (step := self.current_plan.get_next_step()):
            return
        if result.status == "interrupted_by_human":
            self._leave_plan(step, result.feedback)
            return

        # Record worker execution if we have the pending step info
        output = str(getattr(result, "outputs", result))
        if self._pending_step and self._pending_substituted_args is not None:
            self.current_plan.record_worker_execution(
                step=self._pending_step,
                substituted_args=self._pending_substituted_args,
                output=output,
                error=result.reason if result.status == "error" else None,
            )
            self._pending_step = None
            self._pending_substituted_args = None

        if result.status == "error":
            self.current_plan.mark_step_failed(output)
        else:
            self.current_plan.mark_step_complete(step.variable_name, output)

        # Check if we should move to synthesis phase
        if not self.current_plan.get_next_step():
            self.current_phase = ReWOOPhase.SYNTHESIZING

    def _leave_plan(self, step: PlannedStep, feedback: str) -> None:
        """Leave the plan, because one of its steps was not allowed to run.

        The plan would only propose the same step again, and later steps may need its
        result. Let the model decide how to go on instead. The same goes for users who
        reply instead of approving the step: the plan would not take that into account.
        """
        assert self.current_plan
        step.status = "failed"
        step.result = f"Not executed: {feedback}"
        self.current_plan.current_step_index = len(self.current_plan.steps)
        self._pending_step = None
        self._pending_substituted_args = None
        self.current_phase = ReWOOPhase.SYNTHESIZING

    def reset(self) -> None:
        """Reset the strategy state for a new task."""
        self.current_plan = None
        self.current_phase = ReWOOPhase.PLANNING
        self._pending_step = None
        self._pending_substituted_args = None

    def is_plan_complete(self) -> bool:
        """Check if the current plan is fully executed."""
        if not self.current_plan:
            return False
        return self.current_plan.all_complete()
