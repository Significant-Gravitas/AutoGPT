import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { TaskQuote } from "../components/TaskQuote/TaskQuote";

const START = "Can you follow up on the quotes nobody answered?";

describe("TaskQuote", () => {
  test("quotes the customer's message and jumps on click", async () => {
    const onJump = vi.fn();
    render(<TaskQuote title="Follow up" startText={START} onJump={onJump} />);
    const quote = screen.getByRole("button", {
      name: `Jump to where this task started: ${START}`,
    });
    expect(screen.getByText("You")).toBeDefined();
    expect(screen.getByText(START)).toBeDefined();
    await userEvent.click(quote);
    expect(onJump).toHaveBeenCalledTimes(1);
  });

  test("sits on the muted paper with its grey rule, as the mock draws it", () => {
    render(<TaskQuote title="Follow up" startText={START} onJump={vi.fn()} />);
    const quote = screen.getByTestId("task-quote");
    expect(quote.className).toContain("bg-surface-muted");
    expect(quote.className).toContain("border-l-2 border-border-strong");
    expect(quote.className).not.toMatch(/(^| )bg-surface-hover/);
  });

  test("jumps from the keyboard with Enter and Space", async () => {
    const onJump = vi.fn();
    render(<TaskQuote title="Follow up" startText={START} onJump={onJump} />);
    await userEvent.tab();
    expect(document.activeElement).toBe(
      screen.getByRole("button", {
        name: `Jump to where this task started: ${START}`,
      }),
    );
    await userEvent.keyboard("{Enter}");
    expect(onJump).toHaveBeenCalledTimes(1);
    await userEvent.keyboard(" ");
    expect(onJump).toHaveBeenCalledTimes(2);
  });

  test("quotes the title when no message started the task", async () => {
    const onJump = vi.fn();
    render(
      <TaskQuote
        title="Follow up on 10 open quotes"
        startText={null}
        onJump={onJump}
      />,
    );
    expect(screen.getByText("Task")).toBeDefined();
    await userEvent.click(
      screen.getByRole("button", {
        name: "Jump to the task: Follow up on 10 open quotes",
      }),
    );
    expect(onJump).toHaveBeenCalledTimes(1);
  });
});
