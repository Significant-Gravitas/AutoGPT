import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import {
  TaskPointerCard,
  type TaskPointerCardProps,
} from "../components/TaskPointerCard/TaskPointerCard";
import type { ExpertTaskPerson } from "../helpers";

const MAX: ExpertTaskPerson = {
  id: "max",
  name: "Max",
  role: "Sales Development Rep",
  avatarUrl: null,
};
const REMY: ExpertTaskPerson = {
  id: "remy",
  name: "Remy",
  role: "Email Marketing Manager",
  avatarUrl: null,
};

function renderPointer(props: Partial<TaskPointerCardProps> = {}) {
  return render(
    <TaskPointerCard
      title="Follow up with yesterday's quote requests"
      expert={MAX}
      status="working"
      currentLine="Reading the 8 requests"
      chatHref="/copilot?sessionId=max-chat"
      {...props}
    />,
  );
}

describe("TaskPointerCard", () => {
  test("says who has the task, where it stands and where it runs", () => {
    renderPointer();
    expect(
      screen.getByRole("article", {
        name: "Follow up with yesterday's quote requests",
      }),
    ).toBeDefined();
    expect(screen.getByText("Max, Sales Development Rep")).toBeDefined();
    expect(screen.getByText("Reading the 8 requests")).toBeDefined();
    expect(screen.getByText("Status: Working, stage 2 of 4")).toBeDefined();
    expect(screen.getByText("It runs in Max's chat.")).toBeDefined();
    expect(screen.queryByText(/^You can leave/)).toBeNull();
  });

  test("puts the status above the step line, as the task card does", () => {
    renderPointer();
    const status = screen.getByText("Status: Working, stage 2 of 4");
    const line = screen.getByTestId("expert-task-line");
    expect(
      status.compareDocumentPosition(line) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  test("links to the Expert's chat", () => {
    renderPointer({ chatHref: "/copilot?sessionId=max-chat" });
    expect(
      screen
        .getByRole("link", { name: "Open Max's chat" })
        .getAttribute("href"),
    ).toBe("/copilot?sessionId=max-chat");
  });

  test("give it to someone else picks from the team", async () => {
    const onReassign = vi.fn();
    renderPointer({ teammates: [REMY], onReassign });
    await userEvent.click(
      screen.getByRole("button", { name: "Give it to someone else" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", {
        name: "Give it to Remy, Email Marketing Manager",
      }),
    );
    expect(onReassign).toHaveBeenCalledWith("remy");
  });

  test("stop tracking calls back", async () => {
    const onStopTracking = vi.fn();
    renderPointer({ onStopTracking });
    await userEvent.click(
      screen.getByRole("button", { name: "Stop tracking" }),
    );
    expect(onStopTracking).toHaveBeenCalledTimes(1);
  });

  test("once tracking stopped, only the way to the chat is left", () => {
    renderPointer({
      status: "cancelled",
      cancelReason: "untracked",
      teammates: [REMY],
      onReassign: vi.fn(),
      onStopTracking: vi.fn(),
    });
    expect(screen.getByText("Status: Stopped tracking")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Stop tracking" })).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Give it to someone else" }),
    ).toBeNull();
    expect(screen.queryByText(/will answer here in the chat/)).toBeNull();
    expect(
      screen.getByText("It stays in Max's chat, and nothing shows on Home."),
    ).toBeDefined();
    expect(screen.getByRole("link", { name: "Open Max's chat" })).toBeDefined();
  });
});

describe("TaskPointerCard once the task is done", () => {
  test("says where the result is and what came of it", () => {
    renderPointer({
      status: "done",
      resultLine: "Twenty studios, each with a contact",
    });
    expect(screen.getByText("The result is in Max's chat.")).toBeDefined();
    expect(
      screen.getByText("Twenty studios, each with a contact"),
    ).toBeDefined();
    expect(screen.queryByText(/It runs in/)).toBeNull();
  });
});
