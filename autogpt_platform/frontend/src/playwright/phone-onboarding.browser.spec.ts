import { expect, test, type Locator, type Page } from "@playwright/test";

// Onboarding on a phone, in a real browser: what has to be on screen with the
// keyboard open and closed. Chromium has no on-screen keyboard here, so the
// viewport takes the height a phone leaves above it.
const FIXTURE = "/src/playwright/phone-onboarding/index.html";
// Android Chrome, and Safari from 27.3, shrink the page to the space above
// the keyboard.
const ABOVE_KEYBOARD = { width: 360, height: 336 };
// Earlier Safari keeps the page's height and lays the keyboard over it.
const UNDER_KEYBOARD = { width: 402, height: 714 };
const PHONES = [
  { name: "a small Android phone", width: 360, height: 640 },
  { name: "an iPhone SE", width: 375, height: 553 },
  { name: "an iPhone 17", width: 402, height: 714 },
];
const IPHONE =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.0 Mobile/15E148 Safari/604.1";

test.use({ isMobile: true, hasTouch: true });

function answerBox(page: Page) {
  return page.getByRole("textbox", { name: "Chat message input" });
}

function sendButton(page: Page) {
  return page.getByRole("button", { name: "Submit" });
}

function question(page: Page) {
  return page.getByText("what does your business or project look like?");
}

async function boxOf(target: Locator) {
  const box = await target.boundingBox();
  expect(box).not.toBeNull();
  return { ...box!, bottom: box!.y + box!.height };
}

async function open(page: Page, scene: string) {
  await page.goto(`${FIXTURE}?scene=${scene}`);
  await page.evaluate(() => document.fonts.ready);
  await page.locator("body").evaluate(async (body) => {
    await Promise.all(
      body
        .getAnimations({ subtree: true })
        .map((animation) => animation.finished.catch(() => undefined)),
    );
  });
}

// The first load has Vite transform the chat's whole module graph, which can
// take tens of seconds on a cold runner; no test below should pay that.
test.beforeAll(async ({ browser }, testInfo) => {
  testInfo.setTimeout(150_000);
  const page = await browser.newPage();
  await page.goto(`${testInfo.project.use.baseURL}${FIXTURE}`, {
    timeout: 120_000,
  });
  await answerBox(page).waitFor({ timeout: 20_000 });
  await page.close();
});

test("the question, the answer box and Send all fit above an Android keyboard", async ({
  page,
}) => {
  await page.setViewportSize(ABOVE_KEYBOARD);
  await open(page, "interview");
  await answerBox(page).fill("I run a small online shop.");

  const send = await boxOf(sendButton(page));
  const asked = await boxOf(question(page));
  expect(asked.y).toBeGreaterThanOrEqual(0);
  expect(asked.bottom).toBeLessThanOrEqual((await boxOf(answerBox(page))).y);
  expect(send.bottom).toBeLessThanOrEqual(ABOVE_KEYBOARD.height);
  await sendButton(page).click({ trial: true });
});

test("the text box and Send stay whole on a phone held sideways, below its keyboard", async ({
  page,
}) => {
  await page.setViewportSize({ width: 740, height: 160 });
  await open(page, "interview");
  await answerBox(page).fill("I run a small online shop.");

  const card = await boxOf(
    page.getByRole("region", { name: "Interview with Otto" }),
  );
  expect((await boxOf(answerBox(page))).y).toBeGreaterThanOrEqual(card.y);
  expect((await boxOf(sendButton(page))).bottom).toBeLessThanOrEqual(
    card.bottom,
  );
  await sendButton(page).click({ trial: true });
});

test("the question sits right above the answer box, so an iPhone keyboard leaves both in view", async ({
  page,
}) => {
  await page.setViewportSize(UNDER_KEYBOARD);
  await open(page, "interview");

  const gap =
    (await boxOf(answerBox(page))).y - (await boxOf(question(page))).bottom;
  expect(gap).toBeGreaterThan(0);
  expect(gap).toBeLessThan(80);
});

test("Otto's question holds still while the server's copy of the chat takes over", async ({
  page,
}) => {
  await page.setViewportSize(UNDER_KEYBOARD);
  await open(page, "opening");
  await expect(sendButton(page)).toBeDisabled();

  const dimmest = await question(page).evaluate(async (_, text) => {
    function opacityNow() {
      const shown = Array.from(
        document.querySelectorAll('[role="log"] .is-assistant'),
      ).find((row) => row.textContent?.includes(text));
      let opacity = shown ? 1 : 0;
      for (let at = shown; at; at = at.parentElement ?? undefined) {
        opacity *= Number(getComputedStyle(at).opacity);
      }
      return opacity;
    }
    let lowest = opacityNow();
    window.handOver?.();
    const until = performance.now() + 700;
    while (performance.now() < until) {
      await new Promise(requestAnimationFrame);
      lowest = Math.min(lowest, opacityNow());
    }
    return lowest;
  }, "what does your business or project look like?");

  expect(dimmest).toBe(1);
});

test.describe("on an iPhone", () => {
  test.use({ userAgent: IPHONE });

  // Its keyboard turns Shift on by itself after a full stop and a space.
  for (const key of ["Enter", "Shift+Enter"]) {
    test(`the keyboard's Return key sends the answer when it arrives as ${key}`, async ({
      page,
    }) => {
      await page.setViewportSize(ABOVE_KEYBOARD);
      await open(page, "interview");
      await answerBox(page).fill("I run a small online shop.");
      await answerBox(page).press(key);

      await expect(page.getByLabel("Answers sent")).toHaveText(
        JSON.stringify([["I run a small online shop."]]),
      );
      await expect(answerBox(page)).toHaveValue("");
      await expect(answerBox(page)).toHaveAttribute("enterkeyhint", "send");
    });
  }
});

for (const { name, width, height } of PHONES) {
  test(`the welcome screen's button is on screen from the start on ${name}`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height });
    await open(page, "welcome");

    const button = page.getByRole("button", { name: "Meet Otto" });
    const box = await boxOf(button);
    expect(box.y).toBeGreaterThan(0);
    expect(box.bottom).toBeLessThanOrEqual(height);
    await button.click({ trial: true });
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
  });
}
