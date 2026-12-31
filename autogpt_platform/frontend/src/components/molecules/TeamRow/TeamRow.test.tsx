import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { formatTeamSize, nameInSentence, type RowTeam } from "./helpers";
import { TeamChoice } from "./TeamChoice";
import { TeamChoiceList } from "./TeamChoiceList";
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

describe("nameInSentence", () => {
  it("doesn't repeat a name of more than 24 letters", () => {
    expect(nameInSentence("Customer Success, Europe")).toBe(
      "Customer Success, Europe",
    );
    expect(nameInSentence("Customer Success, Europe & Asia")).toBe("the team");
  });
});

describe("TeamChoiceList", () => {
  const TEAMS = "Ada Ben Cleo Dan Eve Finn Gus Hal".split(" ");

  it("searches once there are more than seven, and picks with the keyboard", async () => {
    const onSelect = vi.fn();
    render(
      <TeamChoiceList
        label="Which team?"
        choices={TEAMS.map((name) => ({ id: name, name, row: name }))}
        selectedID="Cleo"
        isDrawer={false}
        onSelect={onSelect}
      />,
    );
    expect(document.activeElement?.textContent).toBe("Cleo");

    await userEvent.keyboard("{ArrowDown}{ArrowDown}{ArrowUp}");
    expect(document.activeElement?.textContent).toBe("Dan");

    await userEvent.type(screen.getByPlaceholderText("Search 8 teams"), "e");
    expect(screen.getAllByRole("radio").map((row) => row.textContent)).toEqual([
      "Ben",
      "Cleo",
      "Eve",
    ]);
    await userEvent.keyboard("{ArrowDown}{Enter}");
    expect(onSelect).toHaveBeenCalledExactlyOnceWith("Ben");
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

  it("keeps its mark when it was picked before it was greyed", () => {
    render(
      <TeamChoice isSelected isDisabled isDrawer={false} onSelect={vi.fn()}>
        <TeamRow team={DESIGN} detail="Noor is already Design's." />
      </TeamChoice>,
    );
    const row = screen.getByRole("radio", { checked: true });
    expect(row.querySelector("svg")).not.toBeNull();
  });
});
