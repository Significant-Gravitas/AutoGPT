import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { StartOver } from "../components/StartOver";

function inline(failure: string | null) {
  return (
    <div role="group" aria-label="line">
      <StartOver
        canCall
        hasKept
        isDisabled={false}
        failure={failure}
        isInline
        onOpen={vi.fn()}
        onCallAgain={vi.fn()}
        onTypeInstead={vi.fn()}
      />
    </div>
  );
}

describe("Start over at the end of the meter's line", () => {
  it("shows a refusal on a line of its own while its ways are closed", () => {
    render(inline("Otto can't chat right now."));

    expect(screen.getByRole("alert").textContent).toBe(
      "Otto can't chat right now.",
    );
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
  });

  it("opens its ways, a call among them, in place of the link", async () => {
    render(inline(null));

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Start over" }));

    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
