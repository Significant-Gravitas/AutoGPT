import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { formatTeamSize, type RowTeam } from "./helpers";
import { TeamChoice } from "./TeamChoice";
import { TeamRow } from "./TeamRow";

const DESIGN: RowTeam = {
  id: "design",
  name: "Design",
  isDefault: false,
  joinPolicy: "OPEN",
  memberCount: 5,
};

describe("formatTeamSize", () => {
  it.each([
    [{}, "5 members"],
    [{ memberCount: 1 }, "1 member"],
    [{ joinPolicy: "PRIVATE" }, "Private · 5 members"],
    [{ isDefault: true }, "Everyone at Acme · 5 members"],
    [{ memberCount: undefined, joinPolicy: "PRIVATE" }, "Private"],
    [{ memberCount: null }, ""],
  ])("says %o as '%s'", (change, words) => {
    expect(formatTeamSize({ ...DESIGN, ...change }, "Acme")).toBe(words);
  });
});

describe("TeamChoice", () => {
  function renderChoice(isDisabled: boolean) {
    const onSelect = vi.fn();
    render(
      <TeamChoice
        isSelected={false}
        isDisabled={isDisabled}
        isDrawer={false}
        onSelect={onSelect}
      >
        <TeamRow team={DESIGN} detail="Noor is already Design's." />
      </TeamChoice>,
    );
    return onSelect;
  }

  it("is picked by a press", async () => {
    const onSelect = renderChoice(false);
    await userEvent.click(screen.getByRole("radio", { name: /^Design/ }));
    expect(onSelect).toHaveBeenCalledOnce();
  });

  it("can be reached and read but not picked when greyed", async () => {
    const onSelect = renderChoice(true);
    const row = screen.getByRole("radio", { name: /^Design/ });

    await userEvent.tab();
    expect(document.activeElement).toBe(row);
    expect(row.getAttribute("aria-disabled")).toBe("true");
    expect(row.textContent).toContain("Noor is already Design's.");
    await userEvent.click(row);
    await userEvent.keyboard("{Enter}");
    expect(onSelect).not.toHaveBeenCalled();
  });
});
