import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { StartOver } from "../components/StartOver";

function startOver(failure: string | null) {
  return (
    <StartOver
      canCall
      hasKept
      isDisabled={false}
      failure={failure}
      onOpen={vi.fn()}
      onCallAgain={vi.fn()}
      onTypeInstead={vi.fn()}
    />
  );
}

describe("Start over under an ending", () => {
  it("shows a refusal above the link while its ways are closed", () => {
    render(startOver("Otto can't chat right now."));

    expect(screen.getByRole("alert").textContent).toBe(
      "Otto can't chat right now.",
    );
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
    expect(screen.queryByRole("group", { name: "Start over" })).toBeNull();
  });

  it("opens its ways, a call among them, in place of the link", async () => {
    render(startOver(null));

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Start over" }));

    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
