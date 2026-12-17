import { expect, type Locator, type Page } from "@playwright/test";

// A task as the chat shows it: the card in the chat of the expert doing the
// work (copilot/components/ExpertTaskCard), the pointer card in the chat that
// handed it out, and the quote above an update.

export function taskCards(page: Page) {
  return page.getByTestId("expert-task-card");
}

/** The chat's card for `taskID` (its element id is `task-<id>`). */
export function taskCard(page: Page, taskID: string) {
  return page.locator(`[data-testid="expert-task-card"][id="task-${taskID}"]`);
}

/** The to-do list's line, "Max's to-do list: 2 of 3 done", as [done, total],
 *  or null while the card has no list. */
export async function doneSteps(card: Locator) {
  const summary = card.getByText(/'s to-do list: \d+ of \d+ done$/);
  if ((await summary.count()) === 0) return null;
  const match = /: (\d+) of (\d+) done$/.exec(
    (await summary.first().textContent()) ?? "",
  );
  return match ? [Number(match[1]), Number(match[2])] : null;
}

/** The chip above the message box that names the chat's open task, with
 *  tasks on (copilot/components/ChatTasks/components/TaskChip). */
export function taskChip(page: Page) {
  return page.getByTestId("task-chip");
}

/** The chip's count, "Write the weekly report: 1 of 3 done", as [done,
 *  total], or null while it shows no count. */
export async function chipSteps(chip: Locator) {
  const match = /: (\d+) of (\d+) done/.exec(
    (await chip.textContent().catch(() => "")) ?? "",
  );
  return match ? [Number(match[1]), Number(match[2])] : null;
}

/**
 * Waits for the mark a card gets when a link lands on it, and returns the
 * mark's outline colour as drawn while it shows. The card also takes focus
 * on arrival, so this is the colour a keyboard focus style would hide.
 */
export async function jumpMarkColour(card: Locator) {
  let colour = "";
  await expect
    .poll(
      async () => {
        colour = await card
          .evaluate((element) =>
            element.getAttribute("data-jump-highlight") === "on"
              ? getComputedStyle(element).outlineColor
              : "",
          )
          .catch(() => "");
        return colour !== "";
      },
      {
        message: "the card should show the mark of the link that landed on it",
        intervals: [50, 100, 100, 200],
        timeout: 30_000,
      },
    )
    .toBe(true);
  return colour;
}

export function taskResult(card: Locator) {
  return card.getByTestId("expert-task-result");
}

/** The sentence a finished task's result leads with: the same words as
 *  Home's result card (the task view's `result_lead`). */
export function resultLead(card: Locator) {
  return card.getByTestId("expert-task-result-lead");
}

/** The next step's row, on a task card or a pointer card. */
export function nextStepOffer(card: Locator) {
  return card.getByTestId("expert-task-next-step");
}

export function scheduledNotice(card: Locator) {
  return card.getByTestId("expert-task-scheduled");
}

export function stuckNotice(card: Locator) {
  return card.getByTestId("expert-task-stuck");
}

export function pointerCards(page: Page) {
  return page.getByTestId("task-pointer-card");
}

export function taskQuotes(page: Page) {
  return page.getByTestId("task-quote");
}

/**
 * Waits until `upper` and `lower` are both drawn with `upper` above `lower`.
 * The chat redraws its rows as the turn's messages and the task's card
 * arrive, so one read of the two boxes can catch either mid-draw.
 */
export async function expectDrawnAbove(
  upper: Locator,
  lower: Locator,
  message: string,
) {
  await expect
    .poll(
      async () => {
        const [upperBox, lowerBox] = await Promise.all([
          upper.boundingBox({ timeout: 5_000 }).catch(() => null),
          lower.boundingBox({ timeout: 5_000 }).catch(() => null),
        ]);
        if (!upperBox || !lowerBox) return "not both drawn";
        return upperBox.y < lowerBox.y ? "above" : "below";
      },
      { message, timeout: 15_000 },
    )
    .toBe("above");
}

/**
 * Starts recording, in the page, every count of done steps a task card's
 * to-do list line shows ("…: 2 of 3 done"), as it changes. A journey reads
 * them with `recordedDoneSteps` to check the list only ever moved forward.
 * Call it once the page has loaded; a reload drops the record.
 */
export async function recordDoneSteps(page: Page) {
  await page.evaluate(() => {
    const seen: number[] = [];
    Object.defineProperty(window, "__journeyDoneSteps", {
      value: seen,
      configurable: true,
    });
    function read() {
      const card = document.querySelector('[data-testid="expert-task-card"]');
      const match = /: (\d+) of \d+ done/.exec(card?.textContent ?? "");
      if (match && seen.at(-1) !== Number(match[1])) {
        seen.push(Number(match[1]));
      }
    }
    read();
    new MutationObserver(read).observe(document.body, {
      subtree: true,
      childList: true,
      characterData: true,
    });
  });
}

/** The counts of done steps the first task card showed, in order. */
export async function recordedDoneSteps(page: Page) {
  return page.evaluate(
    () =>
      (window as unknown as { __journeyDoneSteps?: number[] })
        .__journeyDoneSteps ?? [],
  );
}

/**
 * Starts logging each moment the first task card on the page says "You can
 * leave" while the message box shows no Stop button, which is while no reply
 * runs. Each entry is the card's status and its count of done steps.
 */
export async function recordLeaveAfterReply(page: Page) {
  await page.evaluate(() => {
    const seen: string[] = [];
    Object.defineProperty(window, "__journeyLeaveAfterReply", {
      value: seen,
      configurable: true,
    });
    function read() {
      const card = document.querySelector('[data-testid="expert-task-card"]');
      const text = card?.textContent ?? "";
      if (!text.includes("You can leave")) return;
      if (document.querySelector('button[aria-label="Stop"]')) return;
      const count = /\d+ of \d+ done/.exec(text)?.[0] ?? "no list";
      const entry = `${card?.getAttribute("data-status")}, ${count}`;
      if (seen.at(-1) !== entry) seen.push(entry);
    }
    read();
    new MutationObserver(read).observe(document.body, {
      subtree: true,
      childList: true,
      characterData: true,
      attributes: true,
      attributeFilter: ["aria-label", "data-status"],
    });
  });
}

/** What `recordLeaveAfterReply` logged, in order. */
export async function recordedLeaveAfterReply(page: Page) {
  return page.evaluate(
    () =>
      (window as unknown as { __journeyLeaveAfterReply?: string[] })
        .__journeyLeaveAfterReply ?? [],
  );
}

/** Opens a chat by its id, and waits for its composer. */
export async function openChat(page: Page, sessionID: string, hash = "") {
  await page.goto(`/copilot?sessionId=${sessionID}${hash}`);
  await expect(
    page.getByRole("textbox", { name: "Chat message input" }),
    "the chat should open with its composer",
  ).toBeEditable({ timeout: 30_000 });
}

/**
 * Sends `text` from the chat's composer as a new message. The composer drops
 * an Enter it takes before it is ready and keeps the text, so Enter is
 * pressed again while the text is there and nothing has been sent.
 */
export async function sendMessage(page: Page, text: string) {
  const input = page.getByRole("textbox", { name: "Chat message input" });
  await expect(input).toBeEditable();
  await input.fill(text);
  let sent = false;
  const request = page
    .waitForRequest(
      (request) =>
        request.method() === "POST" &&
        /\/api\/chat\/sessions\/[^/]+\/stream$/.test(
          new URL(request.url()).pathname,
        ),
      { timeout: 20_000 },
    )
    .then(() => {
      sent = true;
    });
  void request.catch(() => undefined);
  await expect(async () => {
    if (!sent && (await input.inputValue()) === text)
      await input.press("Enter");
    expect(sent, "the composer should send the message").toBe(true);
  }).toPass({ timeout: 15_000 });
}
