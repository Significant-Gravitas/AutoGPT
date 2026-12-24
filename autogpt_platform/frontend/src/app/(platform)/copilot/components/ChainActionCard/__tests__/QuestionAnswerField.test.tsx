import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { QuestionAnswerField } from "../QuestionAnswerField";

afterEach(() => {
  vi.restoreAllMocks();
});

function renderField(value = "ねこ") {
  const onSubmit = vi.fn();
  render(
    <QuestionAnswerField
      question={{ question: "Which animal?", keyword: "animal" }}
      value={value}
      labelId="label-1"
      autoFocus={false}
      onChange={() => {}}
      onSubmit={onSubmit}
    />,
  );
  return { textarea: screen.getByRole("textbox"), onSubmit };
}

describe("QuestionAnswerField Enter handling", () => {
  it("advances the pager on a plain Enter", () => {
    const { textarea, onSubmit } = renderField();

    fireEvent.keyDown(textarea, { key: "Enter" });

    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it("does not advance while an IME owns the Enter", () => {
    const { textarea, onSubmit } = renderField();

    fireEvent.keyDown(textarea, { key: "Enter", isComposing: true });
    // Safari's confirming Enter arrives after compositionend.
    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 229 });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("leaves Shift+Enter as the newline", () => {
    const { textarea, onSubmit } = renderField();

    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("advances on a phone's Return though its keyboard has turned Shift on", () => {
    vi.spyOn(navigator, "userAgent", "get").mockReturnValue(
      "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Mobile/15E148 Safari/604.1",
    );
    const { textarea, onSubmit } = renderField("Mostly cats. ");

    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true });

    expect(onSubmit).toHaveBeenCalledTimes(1);
  });
});
