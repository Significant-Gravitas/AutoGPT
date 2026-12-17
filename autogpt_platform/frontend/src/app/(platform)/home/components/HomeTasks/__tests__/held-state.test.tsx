import { act, screen, waitFor, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, test, vi } from "vitest";
import { render } from "@/tests/integrations/test-utils";
import { HomeTasks } from "../HomeTasks";
import { newResults } from "../__fixtures__/edges";
import {
  busyDay,
  firstVisit,
  IDEAS,
  lotsWaiting,
  quietDay,
} from "../__fixtures__/moments";
import { renderHomeTasks } from "./renderHomeTasks";

afterEach(() => {
  vi.useRealTimers();
});

function front() {
  return screen.getByRole("article");
}

function teamCell(name: RegExp) {
  return within(screen.getByRole("region", { name: "Your team" })).getByRole(
    "button",
    { name },
  );
}

describe("What the person did on a card stays with it", () => {
  test("unticked parts stay unticked after stepping to another card and back", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    const card = front();
    await user.click(
      within(card).getByRole("checkbox", { name: /^Include Tom/ }),
    );
    await user.click(
      within(card).getByRole("checkbox", { name: /^Include Aiko/ }),
    );
    expect(
      within(card).getByRole("button", { name: "Send 8 of 10" }),
    ).toBeDefined();

    await user.click(
      screen.getByRole("button", { name: "Refund, card 2 of 5" }),
    );
    await screen.findByRole("heading", {
      name: "OK to refund Brightline Studio $240?",
    });
    await user.click(
      screen.getByRole("button", { name: "10 emails, card 1 of 5" }),
    );

    const back = await screen.findByRole("article", {
      name: "OK to send these 10 quote follow-ups?",
    });
    expect(
      within(back).getByRole("button", { name: "Send 8 of 10" }),
    ).toBeDefined();
    expect(
      (
        within(back).getByRole("checkbox", {
          name: /^Include Tom/,
        }) as HTMLElement
      ).getAttribute("aria-checked"),
    ).toBe("false");
  });

  test("an Expert's sheet shows the same ticks as the card in front", async () => {
    const user = userEvent.setup();
    const { callbacks } = renderHomeTasks(lotsWaiting);

    await user.click(
      within(front()).getByRole("checkbox", { name: /^Include Tom/ }),
    );
    await user.click(teamCell(/^Max,/));
    const sheet = await screen.findByRole("dialog", { name: /Max/ });
    await user.click(
      within(sheet).getByRole("button", { name: "Send 9 of 10" }),
    );

    const [, approved, declined] = callbacks.onAnswerApprovals.mock.calls[0];
    expect(approved).toHaveLength(9);
    expect(declined).toHaveLength(1);
  });

  test("answering a card in an Expert's sheet leaves the card in front where it was", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(teamCell(/^Frankie,/));
    const sheet = await screen.findByRole("dialog", { name: /Frankie/ });
    await user.click(
      within(sheet).getByRole("button", { name: "Refund $240" }),
    );
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    expect(screen.getByText("1 done")).toBeDefined();
    const inFront = within(
      screen.getByRole("group", { name: "Cards" }),
    ).getByRole("button", { current: "step" });
    expect(inFront.getAttribute("aria-label")).toMatch(/^10 emails, card/);
  });
});

describe("Cards that need no answer, and answers Home can't give", () => {
  test("a result offers no Skip for now", () => {
    renderHomeTasks(newResults);

    const ready = screen.getByRole("region", { name: "Ready for you" });
    expect(within(ready).getAllByRole("article")).toHaveLength(
      newResults.cards.length,
    );
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
  });

  test("a question with choices stays when nothing here can answer it", async () => {
    const user = userEvent.setup();
    const onAnswerApprovals = vi.fn();
    render(
      <HomeTasks
        view={{ ...busyDay, cards: [busyDay.cards[2]] }}
        onAnswerApprovals={onAnswerApprovals}
        onSkip={vi.fn()}
        onOpenInChat={vi.fn()}
        onStartIdea={vi.fn()}
        onAnotherIdea={vi.fn()}
        onAcceptStarter={vi.fn()}
      />,
    );

    await user.click(
      screen.getByRole("button", {
        name: "Three things to do before the holidays",
      }),
    );

    expect(
      screen.getByRole("article", {
        name: "Which headline should the December newsletter go out with?",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("heading", { name: "You're clear" })).toBeNull();
  });
});

describe("Focus follows the person's step", () => {
  test("picking a card from the phone's list puts focus on that card", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("button", { name: "1 of 5. See all cards" }),
    );
    const list = await screen.findByRole("dialog");
    await user.click(
      within(list).getByRole("button", { name: "Refund, card 2 of 5" }),
    );

    const heading = await screen.findByRole("heading", {
      name: "OK to refund Brightline Studio $240?",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });

  test("picking another card from +N puts focus on that card", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("button", { name: "2 more cards. See all" }),
    );
    await user.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: "Blog post, card 5 of 5",
      }),
    );

    const heading = await screen.findByRole("heading", {
      name: "OK to publish the December gift guide on your blog?",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });

  test("picking the card already in front from the phone's list gives focus back to the list's button", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(
      screen.getByRole("button", { name: "1 of 5. See all cards" }),
    );
    await user.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: "Refund, card 2 of 5",
      }),
    );
    const heading = await screen.findByRole("heading", {
      name: "OK to refund Brightline Studio $240?",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));

    const dots = screen.getByRole("button", { name: "2 of 5. See all cards" });
    await user.click(dots);
    await user.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: "Refund, card 2 of 5",
      }),
    );

    await waitFor(() => expect(document.activeElement).toBe(dots));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  test("after an answer, picking the card in front from +N gives focus back to +N", async () => {
    const user = userEvent.setup();
    renderHomeTasks(lotsWaiting);

    await user.click(screen.getByRole("button", { name: "Send all 10" }));
    const heading = await screen.findByRole("heading", {
      name: "OK to refund Brightline Studio $240?",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));

    const more = screen.getByRole("button", { name: /more cards?\. See all/ });
    await user.click(more);
    await user.click(
      within(await screen.findByRole("dialog")).getByRole("button", {
        name: /^Refund, card/,
      }),
    );

    await waitFor(() => expect(document.activeElement).toBe(more));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  test("picking a starter from the list puts focus on it in the card", async () => {
    const user = userEvent.setup();
    renderHomeTasks(firstVisit);

    await user.click(
      screen.getByRole("button", { name: /Draft your December newsletter/ }),
    );

    const heading = await screen.findByRole("heading", {
      name: "Want me to draft your December newsletter?",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });

  test("Another idea puts focus on the new idea, so it is read out", async () => {
    const user = userEvent.setup();
    const { callbacks, rerender } = renderHomeTasks(quietDay);

    await user.click(screen.getByRole("button", { name: "Another idea" }));
    rerender(
      <HomeTasks view={{ ...quietDay, idea: IDEAS[1] }} {...callbacks} />,
    );

    const heading = await screen.findByRole("heading", {
      name: "Want me to follow up with last week's quote requests?",
    });
    await waitFor(() => expect(document.activeElement).toBe(heading));
  });
});

describe("The confirmation after an answer", () => {
  test("a second skip is said again and stays its own four seconds", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    renderHomeTasks(lotsWaiting);
    const said = "Moved to the back. It still needs you.";

    await user.click(screen.getByRole("button", { name: "Skip for now" }));
    const first = screen.getByText(said);
    await act(async () => {
      vi.advanceTimersByTime(2_500);
    });
    await user.click(screen.getByRole("button", { name: "Skip for now" }));
    expect(screen.getAllByText(said).some((line) => line !== first)).toBe(true);

    await act(async () => {
      vi.advanceTimersByTime(2_000);
    });
    expect(screen.getAllByText(said).length).toBeGreaterThan(0);
  });
});
