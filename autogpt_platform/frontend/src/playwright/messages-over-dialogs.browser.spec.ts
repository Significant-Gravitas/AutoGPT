import { expect, test, type Locator, type Page } from "@playwright/test";

const SIZES = [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
];

// `dialog` is a drawer at the second size.
const KINDS = ["dialog", "plain", "sheet", "popover"];

async function openHalfFilledForm(page: Page, kind: string) {
  await page.goto(`/src/playwright/messages/index.html?kind=${kind}`);
  await page.getByLabel("Name").fill("Half a na");
  await page.getByRole("button", { name: "Save" }).click();
  const message = page.locator("[data-sonner-toast]");
  await expect(message).toHaveAttribute("data-mounted", "true");
  await message.evaluate((element) =>
    Promise.all(element.getAnimations().map((each) => each.finished)),
  );
  return message;
}

function isInMessage(message: Locator) {
  return message.evaluate((element) =>
    element.contains(document.activeElement),
  );
}

async function tabIntoMessage(page: Page, message: Locator) {
  for (let i = 0; i < 6 && !(await isInMessage(message)); i += 1) {
    await page.keyboard.press("Tab");
  }
  expect(await isInMessage(message)).toBe(true);
}

async function expectFormAsLeft(page: Page) {
  await expect(page.getByLabel("Open")).toHaveText("yes");
  await expect(page.getByLabel("Name")).toHaveValue("Half a na");
}

for (const viewport of SIZES) {
  for (const kind of KINDS) {
    test.describe(`a message over a ${kind} at ${viewport.width} px`, () => {
      test.use({ viewport, hasTouch: viewport.width < 500 });

      async function press(page: Page, name: string) {
        // `click` and `tap` fail when something else lies on top.
        const target = page
          .locator("[data-sonner-toast]")
          .getByRole(name === "Read more" ? "link" : "button", { name });
        await (viewport.width < 500 ? target.tap() : target.click());
      }

      test("its button, link and ✕ can be pressed, and the form stays", async ({
        page,
      }) => {
        const message = await openHalfFilledForm(page, kind);
        await press(page, "Undo");
        await expect(page.getByLabel("Undone")).toHaveText("1");
        await expectFormAsLeft(page);

        await press(page, "Read more");
        await expect(page).toHaveURL(/#read-more$/);
        await expectFormAsLeft(page);

        await press(page, "Close toast");
        await expect(message).toHaveCount(0);
        await expectFormAsLeft(page);
      });

      test("takes no press beside it", async ({ page }) => {
        await openHalfFilledForm(page, kind);
        await page.mouse.click(4, 4);
        await expect(page.getByLabel("Open")).toHaveText("no");
      });

      // The rest is about the focus: a dialog, a drawer and a sheet keep it in
      // the same way.
      if (kind !== "dialog" && kind !== "popover") return;

      test("is reached with Tab, waits there, and gives the focus back", async ({
        page,
      }) => {
        await page.clock.install();
        const message = await openHalfFilledForm(page, kind);
        await tabIntoMessage(page, message);
        // Longer than a message stays by itself, in steps: a slow page has to
        // notice the focus before the time is up.
        for (let i = 0; i < 20; i += 1) await page.clock.runFor(500);
        await expect(message).toHaveCount(1);

        const undo = message.getByRole("button", { name: "Undo" });
        for (let i = 0; i < 5; i += 1) {
          if (await undo.evaluate((it) => it === document.activeElement)) break;
          await page.keyboard.press("Tab");
        }
        await expect(undo).toBeFocused();
        await page.keyboard.press("Enter");
        await expect(page.getByLabel("Undone")).toHaveText("1");

        await page.keyboard.press("Escape");
        expect(await isInMessage(message)).toBe(false);
        expect(
          await page.evaluate(() =>
            Boolean(document.activeElement?.closest('[role="dialog"]')),
          ),
        ).toBe(true);
        await expectFormAsLeft(page);
        // Left, it goes by itself again.
        await expect(async () => {
          await page.clock.runFor(10_000);
          await expect(message).toHaveCount(0, { timeout: 500 });
        }).toPass();
      });

      for (const key of ["Tab", "Shift+Tab"]) {
        test(`lets ${key} go round, back into the form`, async ({ page }) => {
          const message = await openHalfFilledForm(page, kind);
          const visited = ["form"];
          for (let i = 0; i < 12; i += 1) {
            await page.keyboard.press(key);
            visited.push(
              await page.evaluate(() => {
                const focused = document.activeElement;
                if (focused?.closest("[data-sonner-toast]")) return "message";
                return focused?.closest('[role="dialog"]') ? "form" : "page";
              }),
            );
          }
          await expect(message).toHaveCount(1);
          expect(visited).not.toContain("page");
          const round = visited.filter((at, i) => at !== visited[i - 1]);
          expect(round.slice(0, 3)).toEqual(["form", "message", "form"]);
        });
      }
    });
  }
}

test("is still reached once a hint inside the dialog has closed", async ({
  page,
}) => {
  const message = await openHalfFilledForm(page, "dialog-with-hint");
  await page.getByRole("button", { name: "Hint" }).click();
  await expect(page.getByText("Any name will do")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByText("Any name will do")).toHaveCount(0);
  await tabIntoMessage(page, message);
  await expectFormAsLeft(page);
});
