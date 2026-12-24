import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { useChatInput } from "../../ChatInput/useChatInput";
import { CredentialMentionEditor } from "../CredentialMentionEditor";

const MESSAGE = "Check [Work Gmail](credential://google/work-credential-id)";
const IPHONE =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Mobile/15E148 Safari/604.1";

interface Props {
  onSend: (message: string) => void;
  onEnqueue?: (message: string) => Promise<void>;
  isStreaming?: boolean;
  submitOnTouchEnter?: boolean;
}

function Composer({
  onSend,
  onEnqueue,
  isStreaming,
  submitOnTouchEnter,
}: Props) {
  const input = useChatInput({ onSend, onEnqueue, isStreaming });
  return (
    <form onSubmit={input.handleSubmit}>
      <CredentialMentionEditor
        id="chat-input"
        value={input.value}
        onChange={input.setValue}
        onKeyDown={() => {}}
        submitOnTouchEnter={submitOnTouchEnter}
      />
      <button type="submit">Send</button>
    </form>
  );
}

afterEach(() => vi.restoreAllMocks());

describe("mobile composer focus", () => {
  it.each([false, true])(
    "keeps the keyboard dismissed after submitting a badge (streaming: %s)",
    async (isStreaming) => {
      vi.spyOn(window, "matchMedia").mockReturnValue({
        matches: true,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      } as unknown as MediaQueryList);
      const onSend = vi.fn();
      const onEnqueue = vi.fn().mockResolvedValue(undefined);
      render(
        <Composer
          onSend={onSend}
          onEnqueue={onEnqueue}
          isStreaming={isStreaming}
        />,
      );
      const textarea = screen.getByRole("textbox");
      expect(document.activeElement).not.toBe(textarea);
      textarea.focus();
      fireEvent.change(textarea, { target: { value: MESSAGE } });
      const editor = screen.getByRole("textbox");
      expect(editor.tagName).toBe("DIV");
      expect(document.activeElement).toBe(editor);

      fireEvent.submit(
        screen.getByRole("button", { name: "Send" }).closest("form")!,
      );
      await waitFor(() =>
        expect(isStreaming ? onEnqueue : onSend).toHaveBeenCalledWith(MESSAGE),
      );
      const emptyInput = screen.getByRole<HTMLTextAreaElement>("textbox");
      expect(emptyInput.tagName).toBe("TEXTAREA");
      expect(emptyInput.value).toBe("");
      expect(document.activeElement).not.toBe(emptyInput);
    },
  );

  // An iPhone's keyboard turns Shift on by itself after a full stop and a space.
  it.each([false, true])(
    "sends a badge on a phone's Return where the host asked for it (Shift %s)",
    async (shiftKey) => {
      vi.spyOn(navigator, "userAgent", "get").mockReturnValue(IPHONE);
      vi.spyOn(window, "matchMedia").mockReturnValue({
        matches: true,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      } as unknown as MediaQueryList);
      const onSend = vi.fn();
      render(<Composer onSend={onSend} submitOnTouchEnter />);
      fireEvent.change(screen.getByRole("textbox"), {
        target: { value: MESSAGE },
      });
      const editor = screen.getByRole("textbox");
      expect(editor.tagName).toBe("DIV");
      expect(editor.getAttribute("enterkeyhint")).toBe("send");

      fireEvent.keyDown(editor, { key: "Enter", shiftKey });

      await waitFor(() => expect(onSend).toHaveBeenCalledWith(MESSAGE));
    },
  );

  it("keeps desktop focus after submitting a badge", async () => {
    const user = userEvent.setup();
    vi.spyOn(window, "matchMedia").mockReturnValue({
      matches: false,
    } as MediaQueryList);
    const onSend = vi.fn();
    render(<Composer onSend={onSend} />);
    const textarea = screen.getByRole("textbox");
    expect(document.activeElement).toBe(textarea);
    fireEvent.change(textarea, { target: { value: MESSAGE } });
    await user.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(onSend).toHaveBeenCalledWith(MESSAGE));
    expect(document.activeElement).toBe(screen.getByRole("textbox"));
  });
});
