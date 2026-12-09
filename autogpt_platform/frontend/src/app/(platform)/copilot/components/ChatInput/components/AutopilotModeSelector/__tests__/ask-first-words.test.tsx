import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import { AutopilotModeSelector } from "../AutopilotModeSelector";

const flags = vi.hoisted(() => ({ tasks: false }));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === actual.Flag.EXPERT_TASKS ? flags.tasks : false,
  };
});

async function openModes() {
  const user = userEvent.setup();
  render(<AutopilotModeSelector sessionId="chat-1" persistedMode={null} />);
  await user.click(screen.getByRole("button", { name: /Approval mode/ }));
  return screen.findByRole("menuitemradio", { name: /Ask first/ });
}

describe("Ask first's description", () => {
  beforeEach(() => {
    flags.tasks = false;
  });

  it("with tasks on, says work inside the platform runs, never a sandbox", async () => {
    flags.tasks = true;
    const askFirst = await openModes();

    expect(askFirst.textContent).toContain(
      "Asks before every edit or outside action. Work that stays inside the platform runs.",
    );
    expect(document.body.textContent).not.toMatch(/sandbox/i);
  });

  it("with tasks off, reads as on dev", async () => {
    const askFirst = await openModes();

    expect(askFirst.textContent).toContain(
      "Asks before every edit or outside action. Work that stays in its sandbox runs.",
    );
  });
});
