import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { lotsWaiting } from "../__fixtures__/moments";
import { emptyView, max, needsYou } from "../__fixtures__/people";
import type { HomeTaskCardView } from "../types";
import { renderHomeTasks } from "./renderHomeTasks";

function emailList() {
  return screen.getByRole("list", { name: "The 10 emails Max wrote" });
}

describe("A group of approvals from one task", () => {
  test("starts with every email ticked and offers to send all 10", () => {
    renderHomeTasks(lotsWaiting);

    const ticks = within(emailList()).getAllByRole("checkbox");
    expect(ticks).toHaveLength(10);
    ticks.forEach((tick) =>
      expect(tick.getAttribute("aria-checked")).toBe("true"),
    );
    expect(screen.getByRole("button", { name: "Send all 10" })).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Don't send any" }),
    ).toBeDefined();
  });

  test("the main button follows the ticks", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("checkbox", { name: "Include Tom Becker" }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: "Include Ben Carter" }),
    );

    expect(screen.getByRole("button", { name: "Send 8 of 10" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Send all 10" })).toBeNull();

    await user.click(
      screen.getByRole("checkbox", { name: "Include Tom Becker" }),
    );
    expect(screen.getByRole("button", { name: "Send 9 of 10" })).toBeDefined();
  });

  test("sends the ticked ones and declines the unticked ones in one answer", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("checkbox", { name: "Include Tom Becker" }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: "Include Ben Carter" }),
    );
    await user.click(screen.getByRole("button", { name: "Send 8 of 10" }));

    expect(callbacks.onAnswerApprovals).toHaveBeenCalledTimes(1);
    const [cardId, approved, declined] =
      callbacks.onAnswerApprovals.mock.calls[0];
    expect(cardId).toBe("b1");
    expect(approved).toHaveLength(8);
    expect(approved).not.toContain("b1-r2");
    expect(declined).toEqual(["b1-r2", "b1-r10"]);
    expect(
      await screen.findByText(/^8 emails approved\. \w+ is on it\.$/),
    ).toBeDefined();
  });

  test("don't send any declines every email", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(lotsWaiting);

    await user.click(screen.getByRole("button", { name: "Don't send any" }));

    const [, approved, declined] = callbacks.onAnswerApprovals.mock.calls[0];
    expect(approved).toEqual([]);
    expect(declined).toHaveLength(10);
  });

  test("with nothing ticked the button is off and says why", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    for (const tick of within(emailList()).getAllByRole("checkbox")) {
      await user.click(tick);
    }

    const button = screen.getByRole("button", { name: "None ticked" });
    expect(button.hasAttribute("disabled")).toBe(true);
    expect(button.getAttribute("aria-describedby")).toBeTruthy();
    expect(
      screen.getByText(
        'Tick at least one email to send, or pick "Don\'t send any".',
      ),
    ).toBeDefined();
  });

  test("picking a name shows that email", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    expect(screen.getByText("To Priya Nair, Northlight Gallery")).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Read the one for Omar Haddad" }),
    );

    expect(screen.getByText("To Omar Haddad, Haddad Architects")).toBeDefined();
    expect(screen.queryByText("To Priya Nair, Northlight Gallery")).toBeNull();
  });

  test("works from the keyboard: space unticks, enter answers", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(lotsWaiting);

    screen.getByRole("checkbox", { name: "Include Aiko Tanaka" }).focus();
    await user.keyboard(" ");
    expect(screen.getByRole("button", { name: "Send 9 of 10" })).toBeDefined();

    screen.getByRole("button", { name: "Send 9 of 10" }).focus();
    await user.keyboard("{Enter}");
    expect(callbacks.onAnswerApprovals.mock.calls[0][2]).toEqual(["b1-r3"]);
  });
});

function folders(count: number): HomeTaskCardView {
  return {
    id: "f1",
    kind: "approvals",
    label: `${count} folders`,
    expert: max,
    ask: `OK to create these ${count} library folders?`,
    facts: [{ label: "For", value: "Set up client folders", names: true }],
    approvals: {
      verb: "Create",
      pastVerb: "created",
      noun: { one: "library folder", many: "library folders" },
      listTitle: `${count} library folders to create`,
      note: "Untick any you don't want created. Pick one to read it.",
      parts: Array.from({ length: count }, (_, index) => ({
        id: `f1-r${index + 1}`,
        title: `Client ${index + 1}`,
        preview: { paragraphs: [`A folder for Client ${index + 1}.`] },
      })),
    },
  };
}

function renderFolders(count: number) {
  return renderHomeTasks(
    emptyView({ cards: [folders(count)], team: [needsYou(max)] }),
  );
}

/** What a screen reader reads after the button's name. jest-dom is not
 *  registered here, so this follows aria-describedby by hand. */
function descriptionOf(element: HTMLElement) {
  return (element.getAttribute("aria-describedby") ?? "")
    .split(" ")
    .filter(Boolean)
    .map((id) => document.getElementById(id)?.textContent ?? "")
    .join(" ");
}

describe("A group's parts are named in the card, not only in the work pane", () => {
  test("ten parts: the first three by name and how many more, and the buttons say so", () => {
    renderFolders(10);

    const card = screen.getByRole("article", {
      name: "OK to create these 10 library folders?",
    });
    const line = "Client 1, Client 2, Client 3 and 7 more";
    expect(within(card).getByText(line)).toBeDefined();
    const approve = within(card).getByRole("button", { name: "Create all 10" });
    expect(descriptionOf(approve)).toContain("Set up client folders");
    expect(descriptionOf(approve)).toContain(line);
    // Declining acts on every part, so it is described by the task alone.
    expect(
      descriptionOf(
        within(card).getByRole("button", { name: "Don't create any" }),
      ),
    ).toBe("Set up client folders");
  });

  test("the parts unticked are left out of the line the approve button reads", async () => {
    const user = userEvent.setup();
    renderFolders(10);

    await user.click(
      screen.getByRole("checkbox", { name: "Include Client 3" }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: "Include Client 7" }),
    );

    const card = screen.getByRole("article", {
      name: "OK to create these 10 library folders?",
    });
    const line = "Client 1, Client 2, Client 4 and 5 more";
    expect(within(card).getByText(line)).toBeDefined();
    const approve = within(card).getByRole("button", {
      name: "Create 8 of 10",
    });
    expect(descriptionOf(approve)).toBe(`Set up client folders ${line}`);
    expect(
      descriptionOf(
        within(card).getByRole("button", { name: "Don't create any" }),
      ),
    ).toBe("Set up client folders");
  });

  test("the sheet's card names only the parts still ticked", async () => {
    const user = userEvent.setup();
    renderFolders(10);

    await user.click(
      screen.getByRole("checkbox", { name: "Include Client 3" }),
    );
    await user.click(
      within(screen.getByRole("region", { name: "Your team" })).getByRole(
        "button",
        { name: /^Max, Needs you/ },
      ),
    );
    const sheet = await screen.findByRole("dialog", { name: /Max/ });
    const line = "Client 1, Client 2, Client 4 and 6 more";
    expect(within(sheet).getByText(line)).toBeDefined();
    expect(
      descriptionOf(
        within(sheet).getByRole("button", { name: "Create 9 of 10" }),
      ),
    ).toContain(line);
  });

  test("three parts are all named", () => {
    renderFolders(3);

    const card = screen.getByRole("article", {
      name: "OK to create these 3 library folders?",
    });
    const line = "Client 1, Client 2 and Client 3";
    expect(within(card).getByText(line)).toBeDefined();
    expect(
      descriptionOf(within(card).getByRole("button", { name: "Create all 3" })),
    ).toContain(line);
  });

  test("the sheet's compact card, which has no work pane, names them too", async () => {
    const user = userEvent.setup();
    renderFolders(10);

    await user.click(
      within(screen.getByRole("region", { name: "Your team" })).getByRole(
        "button",
        { name: /^Max, Needs you/ },
      ),
    );
    const sheet = await screen.findByRole("dialog", { name: /Max/ });
    const line = "Client 1, Client 2, Client 3 and 7 more";
    expect(within(sheet).getByText(line)).toBeDefined();
    expect(
      descriptionOf(
        within(sheet).getByRole("button", { name: "Create all 10" }),
      ),
    ).toContain(line);
  });

  test("a single approval adds no names line", () => {
    renderFolders(1);

    expect(screen.queryByText(/ and \d+ more$/)).toBeNull();
    expect(
      descriptionOf(screen.getByRole("button", { name: "Create it" })),
    ).toBe("Set up client folders");
  });
});
