import { expect, test, type Page } from "@playwright/test";

const SIZES = [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
];

// `dialog` is a drawer at the second size.
const KINDS = ["dialog", "plain", "sheet"];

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

      // The rest is about the focus, which all of them keep in the same way.
      if (kind !== "dialog") return;

      test("is reached with Tab, waits there, and gives the focus back", async ({
        page,
      }) => {
        const message = await openHalfFilledForm(page, kind);
        const inMessage = () =>
          message.evaluate((element) =>
            element.contains(document.activeElement),
          );
        for (let i = 0; i < 6 && !(await inMessage()); i += 1) {
          await page.keyboard.press("Tab");
        }
        expect(await inMessage()).toBe(true);
        // Longer than a message stays by itself.
        await page.waitForTimeout(6_000);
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
        expect(await inMessage()).toBe(false);
        expect(
          await page.evaluate(() =>
            Boolean(document.activeElement?.closest('[role="dialog"]')),
          ),
        ).toBe(true);
        await expectFormAsLeft(page);
        // Left, it goes by itself again.
        await expect(message).toHaveCount(0, { timeout: 8_000 });
      });

      test("lets Tab go round, back into the form", async ({ page }) => {
        const message = await openHalfFilledForm(page, kind);
        const visited: string[] = [];
        for (let i = 0; i < 12; i += 1) {
          await page.keyboard.press("Tab");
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
        expect(round.length).toBeGreaterThan(2);
      });
    });
  }
}
