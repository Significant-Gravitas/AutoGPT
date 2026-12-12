import { describe, expect, test } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import { TaskStatusDot } from "../components/TaskStatusDot/TaskStatusDot";

function dot() {
  return screen.getByTestId("task-status-dot");
}

describe("TaskStatusDot", () => {
  test("a dot in a line is size-1.5, a dot on a face is size-2 with a ring", () => {
    const { unmount } = render(<TaskStatusDot tone="needs_you" place="line" />);
    expect(dot().className).toContain("size-1.5");
    expect(dot().className).not.toContain("ring-2");
    unmount();

    render(<TaskStatusDot tone="needs_you" place="face" />);
    expect(dot().className).toContain("size-2");
    expect(dot().className).toContain("ring-2 ring-surface");
  });

  test.each([
    ["needs_you", "bg-warning"],
    ["new", "bg-info"],
    ["working", "bg-action"],
    ["muted", "bg-fill-medium"],
  ] as const)("%s is %s, a mark that says nothing aloud", (tone, role) => {
    render(<TaskStatusDot tone={tone} place="line" />);
    expect(dot().className).toContain(role);
    expect(dot().getAttribute("aria-hidden")).toBe("true");
    expect(dot().getAttribute("data-tone")).toBe(tone);
  });

  test("working pulses only while live", () => {
    const { unmount } = render(
      <TaskStatusDot tone="working" place="line" live />,
    );
    expect(dot().className).toContain("motion-safe:animate-pulse");
    unmount();

    render(<TaskStatusDot tone="working" place="line" />);
    expect(dot().className).not.toContain("animate-pulse");
  });

  test("only working pulses", () => {
    render(<TaskStatusDot tone="new" place="face" live />);
    expect(dot().className).not.toContain("animate-pulse");
  });
});
