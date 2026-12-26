from __future__ import annotations

from typing import Any, Literal, Optional, TypeVar

from pydantic import BaseModel
from pydantic.json_schema import (
    DEFAULT_REF_TEMPLATE,
    GenerateJsonSchema,
    JsonSchemaMode,
)

from forge.llm.providers.schema import AssistantChatMessage, AssistantFunctionCall

from .utils import ModelWithSummary


class ActionProposal(BaseModel):
    thoughts: str | ModelWithSummary
    use_tool: AssistantFunctionCall
    use_tools: Optional[list[AssistantFunctionCall]] = None
    """
    List of tools to execute in parallel. If None, only use_tool is executed.
    When set, use_tool should be the first item for backwards compatibility.
    """

    raw_message: AssistantChatMessage = None  # type: ignore
    """
    The message from which the action proposal was parsed. To be set by the parser.
    """

    @property
    def explanation(self) -> str:
        """What the model says about this action. This is only meant for the user."""
        thoughts = self.thoughts
        text = thoughts if isinstance(thoughts, str) else thoughts.summary()
        return text or (self.raw_message.thinking if self.raw_message else "")

    def get_tools(self) -> list[AssistantFunctionCall]:
        """Get all tools to execute. Returns use_tools if set, otherwise [use_tool]."""
        if self.use_tools:
            return self.use_tools
        return [self.use_tool]

    def match_results(
        self, result: ActionResult
    ) -> list[tuple[AssistantFunctionCall, ActionResult]]:
        """Pair each tool with its own result."""
        tools = self.get_tools()
        return list(zip(tools, result.calls or [result] * len(tools)))

    @classmethod
    def model_json_schema(
        cls,
        by_alias: bool = True,
        ref_template: str = DEFAULT_REF_TEMPLATE,
        schema_generator: type[GenerateJsonSchema] = GenerateJsonSchema,
        mode: JsonSchemaMode = "validation",
        **kwargs,
    ):
        """
        The schema for this ActionProposal model, excluding the 'raw_message' property.
        """
        schema = super().model_json_schema(
            by_alias=by_alias,
            ref_template=ref_template,
            schema_generator=schema_generator,
            mode=mode,
            **kwargs,
        )
        # Exclude internal fields from schema (must check because schema is cached)
        if "raw_message" in schema["properties"]:
            del schema["properties"]["raw_message"]
        if "use_tools" in schema["properties"]:
            del schema["properties"]["use_tools"]
        return schema


AnyProposal = TypeVar("AnyProposal", bound=ActionProposal)


class ActionSuccessResult(BaseModel):
    outputs: Any
    calls: Optional[list[ActionSuccessResult | ActionErrorResult]] = None
    """The result of each tool, if several were called at once."""
    status: Literal["success"] = "success"

    def __str__(self) -> str:
        if self.calls:
            return str(self.outputs)
        outputs = str(self.outputs).replace("```", r"\```")
        multiline = "\n" in outputs
        return f"```\n{self.outputs}\n```" if multiline else str(self.outputs)


class ErrorInfo(BaseModel):
    args: tuple
    message: str
    exception_type: str
    repr: str

    @staticmethod
    def from_exception(exception: Exception) -> ErrorInfo:
        return ErrorInfo(
            args=exception.args,
            message=getattr(exception, "message", exception.args[0]),
            exception_type=exception.__class__.__name__,
            repr=repr(exception),
        )

    def __str__(self):
        return repr(self)

    def __repr__(self):
        return self.repr


class ActionErrorResult(BaseModel):
    reason: str
    error: Optional[ErrorInfo] = None
    calls: Optional[list[ActionErrorResult]] = None
    """The result of each tool, if several were called at once and all failed."""
    status: Literal["error"] = "error"

    @staticmethod
    def from_exception(exception: Exception) -> ActionErrorResult:
        return ActionErrorResult(
            reason=getattr(exception, "message", exception.args[0]),
            error=ErrorInfo.from_exception(exception),
        )

    def __str__(self) -> str:
        if self.calls:
            return self.reason
        return f"Action failed: '{self.reason}'"


class ActionInterruptedByHuman(BaseModel):
    feedback: str
    calls: None = None
    """None of the tools were executed, so there is a single result for all of them."""
    status: Literal["interrupted_by_human"] = "interrupted_by_human"

    def __str__(self) -> str:
        return (
            'The user interrupted the action with the following feedback: "%s"'
            % self.feedback
        )


ActionResult = ActionSuccessResult | ActionErrorResult | ActionInterruptedByHuman


def combine_results(
    tools: list[AssistantFunctionCall],
    results: list[ActionSuccessResult | ActionErrorResult],
) -> ActionSuccessResult | ActionErrorResult:
    """Combine the results of tools that were called at once.

    This counts as a success if any of them worked.
    """
    if len(results) == 1:
        return results[0]
    overview = "\n\n".join(
        f"{i}. {tool.name}:" + ("\n" if "\n" in str(result) else " ") + str(result)
        for i, (tool, result) in enumerate(zip(tools, results), 1)
    )
    errors = [result for result in results if isinstance(result, ActionErrorResult)]
    if len(errors) == len(results):
        return ActionErrorResult(reason=overview, calls=errors)
    return ActionSuccessResult(outputs=overview, calls=results)
