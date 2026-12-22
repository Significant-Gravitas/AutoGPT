import { expect, test, type Locator, type Page } from "@playwright/test";

// The chat's height on an iPhone 17 Pro in Safari 27.3 (402 x 874 points).
// The page starts under the 62-point status bar, and Safari's bottom toolbar
// covers the last 98 points, so innerHeight is 714. Safari still reported
// 100svh as the whole screen, which sank the message box under the toolbar.
// Chromium's 100svh is the viewport's height, so a viewport as tall as the
// screen with a smaller innerHeight reproduces the same disagreement.
const FIXTURE = "/src/playwright/chat-viewport/index.html";
const PHONE = { width: 402, height: 874 };
const ABOVE_TOOLBAR = 714;
// With interactive-widget=resizes-content, Android Chrome and Safari 27.3
// shrink the whole layout to the space above the keyboard (336 points here).
const ABOVE_KEYBOARD = 476;

interface ReportedViewport {
  reportViewport(height: number, scale: number): void;
}

interface ChatSwitch {
  showChat(shown: boolean): void;
}

function showChat(page: Page, shown: boolean) {
  return page.evaluate(
    (nextShown) => (window as unknown as ChatSwitch).showChat(nextShown),
    shown,
  );
}

/** Makes the page report `height` as innerHeight, as Safari does when its
 *  toolbar covers the bottom of a viewport that 100svh says is taller. */
async function reportInnerHeight(page: Page, height: number) {
  await page.addInitScript((initialHeight) => {
    let height = initialHeight;
    let scale = 1;
    Object.defineProperty(window, "innerHeight", {
      configurable: true,
      get: () => height,
    });
    const viewport = window.visualViewport;
    if (viewport)
      Object.defineProperty(viewport, "scale", {
        configurable: true,
        get: () => scale,
      });
    const reported: ReportedViewport = {
      reportViewport(nextHeight, nextScale) {
        height = nextHeight;
        scale = nextScale;
        window.dispatchEvent(new Event("resize"));
        window.visualViewport?.dispatchEvent(new Event("resize"));
      },
    };
    Object.assign(window, reported);
  }, height);
}

function changeViewport(page: Page, height: number, scale = 1) {
  return page.evaluate(
    ([nextHeight, nextScale]) =>
      (window as unknown as ReportedViewport).reportViewport(
        nextHeight,
        nextScale,
      ),
    [height, scale] as const,
  );
}

async function bottomOf(target: Locator) {
  const box = await target.boundingBox();
  expect(box).not.toBeNull();
  return box!.y + box!.height;
}

async function heightOf(target: Locator) {
  const box = await target.boundingBox();
  expect(box).not.toBeNull();
  return box!.height;
}

function messageBox(page: Page) {
  return page.getByRole("textbox", { name: "Message", exact: true });
}

function chat(page: Page) {
  return page.locator('[data-slot="sidebar-wrapper"]');
}

// The first load has Vite transform the shell's module graph, which can take
// tens of seconds on a cold runner; no test below should pay that.
test.beforeAll(async ({ browser }, testInfo) => {
  testInfo.setTimeout(150_000);
  const page = await browser.newPage();
  await page.goto(`${testInfo.project.use.baseURL}${FIXTURE}`, {
    timeout: 120_000,
  });
  await messageBox(page).waitFor({ timeout: 20_000 });
  await page.close();
});

test.describe("on a phone", () => {
  test.use({
    viewport: PHONE,
    isMobile: true,
    hasTouch: true,
    deviceScaleFactor: 3,
  });

  test("the message box stays above Safari's toolbar when 100svh runs under it", async ({
    page,
  }) => {
    await reportInnerHeight(page, ABOVE_TOOLBAR);
    await page.goto(FIXTURE);
    await expect(messageBox(page)).toBeVisible();

    await expect.poll(() => heightOf(chat(page))).toBeCloseTo(715, 0);
    expect(await bottomOf(messageBox(page))).toBeLessThanOrEqual(ABOVE_TOOLBAR);
  });

  test("the message box follows the visible height as it changes", async ({
    page,
  }) => {
    await reportInnerHeight(page, PHONE.height);
    await page.goto(FIXTURE);
    await expect(messageBox(page)).toBeVisible();
    await expect
      .poll(() => bottomOf(messageBox(page)))
      .toBeGreaterThan(ABOVE_TOOLBAR);

    await changeViewport(page, ABOVE_TOOLBAR);
    await expect
      .poll(() => bottomOf(messageBox(page)))
      .toBeLessThanOrEqual(ABOVE_TOOLBAR);

    await changeViewport(page, PHONE.height);
    await expect
      .poll(() => bottomOf(messageBox(page)))
      .toBeGreaterThan(ABOVE_TOOLBAR);
  });

  test("the message box stays above the keyboard while typing and above the toolbar once it closes", async ({
    page,
  }) => {
    await reportInnerHeight(page, ABOVE_TOOLBAR);
    await page.goto(FIXTURE);
    const box = messageBox(page);
    await box.click();

    await page.setViewportSize({ width: PHONE.width, height: ABOVE_KEYBOARD });
    await changeViewport(page, ABOVE_KEYBOARD);
    await expect.poll(() => bottomOf(box)).toBeLessThanOrEqual(ABOVE_KEYBOARD);
    const bottomWhileTyping = await bottomOf(box);
    await box.pressSequentially("Is this still the case?");
    expect(await bottomOf(box)).toBe(bottomWhileTyping);

    // Sending closes the keyboard, and Safari goes back to reporting 100svh
    // as the whole screen.
    await page.setViewportSize(PHONE);
    await changeViewport(page, ABOVE_TOOLBAR);
    await expect.poll(() => bottomOf(box)).toBeLessThanOrEqual(ABOVE_TOOLBAR);
  });

  test("pinching to zoom leaves the chat's height alone", async ({ page }) => {
    await reportInnerHeight(page, ABOVE_TOOLBAR);
    await page.goto(FIXTURE);
    await expect(messageBox(page)).toBeVisible();
    await expect.poll(() => heightOf(chat(page))).toBeCloseTo(715, 0);

    await changeViewport(page, ABOVE_TOOLBAR / 2, 2);
    // Give a re-render the chance to happen before checking it did not.
    await page.evaluate(
      () => new Promise((resolve) => requestAnimationFrame(resolve)),
    );
    expect(await heightOf(chat(page))).toBeCloseTo(715, 0);
  });

  test("coming back to the chat while zoomed starts from 100svh, not the last visit's height", async ({
    page,
  }) => {
    await reportInnerHeight(page, ABOVE_TOOLBAR);
    await page.goto(FIXTURE);
    await expect(messageBox(page)).toBeVisible();
    await expect.poll(() => heightOf(chat(page))).toBeCloseTo(715, 0);

    // Leave the chat, turn the phone and zoom in, then come back.
    await showChat(page, false);
    await expect(messageBox(page)).toHaveCount(0);
    await changeViewport(page, ABOVE_TOOLBAR / 2, 2);
    await showChat(page, true);
    await expect(messageBox(page)).toBeVisible();

    await expect.poll(() => heightOf(chat(page))).toBeCloseTo(PHONE.height, 0);
  });
});

test("a page that reports no visible height keeps the chat at 100svh", async ({
  page,
}) => {
  await page.setViewportSize(PHONE);
  await reportInnerHeight(page, 0);
  await page.goto(FIXTURE);
  await expect(messageBox(page)).toBeVisible();

  await expect.poll(() => heightOf(chat(page))).toBeCloseTo(PHONE.height, 0);
});

test("on a desktop the chat still fills the window", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(FIXTURE);
  await expect(messageBox(page)).toBeVisible();

  await expect.poll(() => heightOf(chat(page))).toBeCloseTo(900, 0);
  expect(await bottomOf(messageBox(page))).toBeGreaterThan(800);
});
