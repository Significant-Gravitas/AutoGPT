import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { PromptInput, PromptInputTextarea } from "../PromptInput";

const IPHONE =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Mobile/15E148 Safari/604.1";
const TABLET =
  "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36";

function renderComposer({ submitOnTouchEnter = false } = {}) {
  const onSubmit = vi.fn();
  render(
    <PromptInput onSubmit={onSubmit}>
      <PromptInputTextarea
        aria-label="Message"
        value="こんにちは"
        onChange={() => {}}
        submitOnTouchEnter={submitOnTouchEnter}
      />
    </PromptInput>,
  );
  return { textarea: screen.getByLabelText("Message"), onSubmit };
}

describe("PromptInputTextarea Enter handling", () => {
  it("submits the message on a plain Enter", () => {
    const { textarea, onSubmit } = renderComposer();

    fireEvent.keyDown(textarea, { key: "Enter" });

    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(onSubmit.mock.calls[0][0]).toBe("こんにちは");
  });

  it("does not submit while an IME is composing", () => {
    const { textarea, onSubmit } = renderComposer();

    fireEvent.keyDown(textarea, { key: "Enter", isComposing: true });
    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 229 });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  // This component used to track composition itself with
  // onCompositionStart/onCompositionEnd state. That layer is gone, so walk the
  // full browser sequence and prove the keydown flags alone are sufficient.
  it("submits only after the composition has ended", () => {
    const { textarea, onSubmit } = renderComposer();

    fireEvent.compositionStart(textarea, { data: "ねこ" });
    // Chrome and Firefox flag the confirming Enter itself.
    fireEvent.keyDown(textarea, { key: "Enter", isComposing: true });
    expect(onSubmit).not.toHaveBeenCalled();

    fireEvent.compositionEnd(textarea, { data: "猫" });
    // Safari fires its confirming Enter after compositionend, with
    // isComposing already false and only keyCode 229 left to go on.
    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 229 });
    expect(onSubmit).not.toHaveBeenCalled();

    // The next Enter is the user asking to send.
    fireEvent.keyDown(textarea, { key: "Enter", keyCode: 13 });
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it("does not submit on Shift+Enter", () => {
    const { textarea, onSubmit } = renderComposer();

    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("does not submit on Enter on touch devices", () => {
    window.matchMedia = vi.fn().mockReturnValue({ matches: true });
    try {
      const { textarea, onSubmit } = renderComposer();

      fireEvent.keyDown(textarea, { key: "Enter" });

      expect(onSubmit).not.toHaveBeenCalled();
    } finally {
      // @ts-expect-error jsdom has no matchMedia by default
      delete window.matchMedia;
    }
  });

  // An iPhone's keyboard turns Shift on by itself after a full stop and a space,
  // and a tablet's Shift+Enter is typed on purpose at a real keyboard.
  it.each([
    { device: "a phone", userAgent: IPHONE, shiftKey: false, sent: 1 },
    { device: "a phone", userAgent: IPHONE, shiftKey: true, sent: 1 },
    { device: "a tablet", userAgent: TABLET, shiftKey: false, sent: 1 },
    { device: "a tablet", userAgent: TABLET, shiftKey: true, sent: 0 },
  ])(
    "sends $sent on the Enter of $device where the host asked for it (Shift $shiftKey)",
    ({ userAgent, shiftKey, sent }) => {
      const agent = vi.spyOn(navigator, "userAgent", "get");
      agent.mockReturnValue(userAgent);
      window.matchMedia = vi.fn().mockReturnValue({ matches: true });
      try {
        const { textarea, onSubmit } = renderComposer({
          submitOnTouchEnter: true,
        });

        fireEvent.keyDown(textarea, { key: "Enter", shiftKey });

        expect(onSubmit).toHaveBeenCalledTimes(sent);
        expect(textarea.getAttribute("enterkeyhint")).toBe("send");
      } finally {
        agent.mockRestore();
        // @ts-expect-error jsdom has no matchMedia by default
        delete window.matchMedia;
      }
    },
  );

  it("keeps Shift+Enter a new line at a real keyboard, whatever the host asked for on touch", () => {
    const { textarea, onSubmit } = renderComposer({ submitOnTouchEnter: true });

    fireEvent.keyDown(textarea, { key: "Enter", shiftKey: true });

    expect(onSubmit).not.toHaveBeenCalled();
  });

  it("lets a consumer onKeyDown claim the key first", () => {
    const onSubmit = vi.fn();
    render(
      <PromptInput onSubmit={onSubmit}>
        <PromptInputTextarea
          aria-label="Message"
          value="hi"
          onChange={() => {}}
          onKeyDown={(e) => e.preventDefault()}
        />
      </PromptInput>,
    );

    fireEvent.keyDown(screen.getByLabelText("Message"), { key: "Enter" });

    expect(onSubmit).not.toHaveBeenCalled();
  });
});
