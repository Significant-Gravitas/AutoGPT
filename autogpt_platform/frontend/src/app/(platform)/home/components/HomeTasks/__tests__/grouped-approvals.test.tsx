import { screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";
import { lotsWaiting } from "../__fixtures__/moments";
import { emptyView, max, needsYou } from "../__fixtures__/people";
import type { HomeTaskApprovalPart, HomeTaskCardView } from "../types";
import { renderHomeTasks } from "./renderHomeTasks";

function emailList() {
  return screen.getByRole("list", { name: "The 10 emails Max wrote" });
}

/** The first three parts show; the rest wait behind "Show 7 more". */
async function showEveryEmail(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: "Show 7 more" }));
}

describe("A group of approvals from one task", () => {
  test("starts with every email ticked and offers to send all 10", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await showEveryEmail(user);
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

    await showEveryEmail(user);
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

    await showEveryEmail(user);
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
      await screen.findByText(/^8 approved\. \w+ is on it\.$/),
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

    await showEveryEmail(user);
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

  test("the pane says how many there are and what to do with them", () => {
    renderHomeTasks(lotsWaiting);

    expect(
      screen.getByRole("heading", {
        name: "10 emails. Pick one to read it. Untick any to leave out.",
      }),
    ).toBeDefined();
  });

  test("a part opens in place under its own row", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    const rows = within(emailList()).getAllByRole("listitem");
    const priya = within(rows[0]).getByRole("button", { name: "Priya Nair" });
    const tom = within(rows[1]).getByRole("button", { name: "Tom Becker" });
    expect(priya.getAttribute("aria-expanded")).toBe("true");
    expect(
      within(rows[0]).getByText(
        "To Priya Nair, Northlight Gallery. From your own email address.",
      ),
    ).toBeDefined();
    expect(tom.getAttribute("aria-expanded")).toBe("false");

    await user.click(tom);

    expect(tom.getAttribute("aria-expanded")).toBe("true");
    expect(
      within(rows[1]).getByText(
        "To Tom Becker, Becker & Sohn. From your own email address.",
      ),
    ).toBeDefined();
    expect(priya.getAttribute("aria-expanded")).toBe("false");
    expect(
      screen.queryByText(
        "To Priya Nair, Northlight Gallery. From your own email address.",
      ),
    ).toBeNull();

    await user.click(tom);

    expect(tom.getAttribute("aria-expanded")).toBe("false");
    expect(
      screen.queryByText(
        "To Tom Becker, Becker & Sohn. From your own email address.",
      ),
    ).toBeNull();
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

function folders(
  count: number,
  part: (index: number) => Partial<HomeTaskApprovalPart> = () => ({}),
): HomeTaskCardView {
  return {
    id: "f1",
    kind: "approvals",
    label: `${count} folders`,
    expert: max,
    ask: `OK to create these ${count} library folders?`,
    title: "Set up client folders",
    approvals: {
      verb: "Create",
      pastVerb: "created",
      noun: { one: "library folder", many: "library folders" },
      listTitle: `${count} library folders to create`,
      parts: Array.from({ length: count }, (_, index) => ({
        id: `f1-r${index + 1}`,
        title: `Client ${index + 1}`,
        preview: { paragraphs: [`A folder for Client ${index + 1}.`] },
        ...part(index),
      })),
    },
  };
}

function renderFolders(count: number, part?: Parameters<typeof folders>[1]) {
  return renderHomeTasks(
    emptyView({ cards: [folders(count, part)], team: [needsYou(max)] }),
  );
}

function folderList(count: number) {
  return screen.getByRole("list", {
    name: `${count} library folders to create`,
  });
}

describe("Each part is a row that opens in place", () => {
  test("a part with nothing more to show does not open", () => {
    renderFolders(3, (index) => (index === 1 ? { preview: undefined } : {}));

    const rows = within(folderList(3)).getAllByRole("listitem");
    expect(
      within(rows[0])
        .getByRole("button", { name: "Client 1" })
        .getAttribute("aria-expanded"),
    ).toBe("true");
    expect(within(rows[1]).queryByRole("button")).toBeNull();
    expect(rows[1].querySelector("[aria-expanded]")).toBeNull();
    expect(
      within(rows[1]).getByRole("checkbox", { name: "Include Client 2" }),
    ).toBeDefined();
  });

  test("with no part to open, the pane does not offer to pick one", () => {
    renderFolders(3, () => ({ preview: undefined }));

    expect(
      screen.getByRole("heading", {
        name: "3 library folders. Untick any to leave out.",
      }),
    ).toBeDefined();
  });

  test("the first three parts show, then Show 5 more", async () => {
    const user = userEvent.setup();
    renderFolders(8);

    expect(within(folderList(8)).getAllByRole("listitem")).toHaveLength(3);
    await user.click(screen.getByRole("button", { name: "Show 5 more" }));

    expect(within(folderList(8)).getAllByRole("listitem")).toHaveLength(8);
    expect(
      screen.queryByRole("button", { name: /^Show \d+ more$/ }),
    ).toBeNull();
    expect(document.activeElement).toBe(
      screen.getByRole("checkbox", { name: "Include Client 4" }),
    );
  });

  test("a long part title wraps to two lines and is never cut mid-word", () => {
    const title = "Find the head of partnerships at every studio on the list";
    const subtitle =
      "From each studio's own site and public profiles, with one line on what they shipped this year";
    renderFolders(2, (index) => (index === 0 ? { title, subtitle } : {}));

    const shown = screen.getByText(title);
    expect(shown.className).not.toMatch(/\btruncate\b|line-clamp|nowrap/);
    expect(shown.className).toMatch(/\bbreak-words\b/);
    const line = screen.getByText(subtitle);
    expect(line.className).not.toMatch(/\btruncate\b/);
    expect(line.className).toMatch(/\bline-clamp-2\b/);
  });

  test("an unticked part is still declined", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderFolders(8);

    await user.click(screen.getByRole("button", { name: "Show 5 more" }));
    await user.click(
      screen.getByRole("checkbox", { name: "Include Client 2" }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: "Include Client 7" }),
    );
    await user.click(screen.getByRole("button", { name: "Create 6 of 8" }));

    const [, approved, declined] = callbacks.onAnswerApprovals.mock.calls[0];
    expect(approved).toHaveLength(6);
    expect(declined).toEqual(["f1-r2", "f1-r7"]);
  });
});

/** What a screen reader reads after the button's name. jest-dom is not
 *  registered here, so this follows aria-describedby by hand. */
function descriptionOf(element: HTMLElement) {
  return (element.getAttribute("aria-describedby") ?? "")
    .split(" ")
    .filter(Boolean)
    .map((id) => document.getElementById(id)?.textContent ?? "")
    .join(" ");
}

describe("A group's parts are named for screen readers on Home and shown in the sheet", () => {
  test("ten parts: the first three by name and how many more, and the buttons say so", () => {
    renderFolders(10);

    const card = screen.getByRole("article", {
      name: "OK to create these 10 library folders?",
    });
    const line = "Client 1, Client 2, Client 3 and 7 more";
    // On Home, at any width, the parts pane shows the rows, so the line is
    // read out only.
    expect(within(card).getByText(line).className).toMatch(
      /(^|\s)sr-only(\s|$)/,
    );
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

    await user.click(screen.getByRole("button", { name: "Show 7 more" }));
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
    expect(within(sheet).getByText(line).className).not.toMatch(/sr-only/);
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
