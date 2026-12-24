import { expect, test, type Locator, type Page } from "@playwright/test";

// The expert page's header in a real browser, from the sm breakpoint up, with
// the budget card at its tallest: the week and both optional limits used up,
// each saying when it resets. The cover must hold the card, and every button
// in the header, the card's own included, must still take a click.
const FIXTURE = "/src/playwright/expert-header/index.html?limits=2&spent";
const WIDTHS = [640, 768, 1024, 1280, 1440];
const HEADER_BUTTONS = [
  { name: "Chat", clicks: "Chat clicks" },
  { name: "Edit Soul", clicks: "Edit Soul clicks" },
];
const CARD_BUTTONS = [
  "Edit budget",
  "Reset weekly spend",
  "Reset 5-hour spend",
  "Reset daily spend",
];

async function settle(page: Page) {
  await page.evaluate(() => document.fonts.ready);
  await page.locator("body").evaluate(async (body) => {
    await Promise.all(
      body
        .getAnimations({ subtree: true })
        .map((animation) => animation.finished.catch(() => undefined)),
    );
  });
}

async function centreOf(target: Locator) {
  const box = await target.boundingBox();
  expect(box).not.toBeNull();
  return { x: box!.x + box!.width / 2, y: box!.y + box!.height / 2 };
}

function takesTheHitAt(target: Locator, point: { x: number; y: number }) {
  return target.evaluate(
    (element, at) => element.contains(document.elementFromPoint(at.x, at.y)),
    point,
  );
}

// The first load has Vite transform the header's whole module graph, which
// can take tens of seconds on a cold runner; no test below should pay that.
test.beforeAll(async ({ browser }, testInfo) => {
  testInfo.setTimeout(150_000);
  const page = await browser.newPage();
  await page.goto(`${testInfo.project.use.baseURL}${FIXTURE}`, {
    timeout: 120_000,
  });
  await page
    .getByRole("region", { name: "Maria budget" })
    .waitFor({ timeout: 20_000 });
  await page.close();
});

for (const width of WIDTHS) {
  test(`at ${width} px the cover holds the budget card and every button takes a click`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(FIXTURE);
    const card = page.getByRole("region", { name: "Maria budget" });
    await expect(
      card.getByText(/^5-hour · limit reached, resets at \d/),
    ).toBeVisible();
    await expect(
      card.getByText(/^Daily · limit reached, resets at \d/),
    ).toBeVisible();
    await settle(page);

    // The coloured cover itself, not only the grid cell it sits in.
    const cover = await page
      .locator("header > div > div")
      .first()
      .boundingBox();
    const box = await card.boundingBox();
    expect(cover).not.toBeNull();
    expect(box).not.toBeNull();
    expect(box!.y, "the card's top on the cover").toBeGreaterThanOrEqual(
      cover!.y,
    );
    expect(
      box!.y + box!.height,
      "the card's bottom on the cover",
    ).toBeLessThanOrEqual(cover!.y + cover!.height);

    for (const name of CARD_BUTTONS) {
      const button = card.getByRole("button", { name, exact: true });
      expect(
        await takesTheHitAt(button, await centreOf(button)),
        `${name}'s centre at ${width} px`,
      ).toBe(true);
    }
    for (const { name, clicks } of HEADER_BUTTONS) {
      const button = page.getByRole("button", { name, exact: true });
      const centre = await centreOf(button);
      expect(
        await takesTheHitAt(button, centre),
        `${name}'s centre at ${width} px`,
      ).toBe(true);

      await page.mouse.click(centre.x, centre.y);
      await expect(page.getByRole("status", { name: clicks })).toHaveText("1");
    }
  });
}
