import { expect, test, type Locator, type Page } from "@playwright/test";

const SIZES = [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
];

// `dialog` is a drawer at the second size.
const KINDS = ["dialog", "plain", "sheet", "popover"];

/** Nobody can go to one that hasn't faded in yet. */
function haveArrived(messages: Locator) {
  return messages.evaluateAll((elements) =>
    Promise.all(
      elements
        .flatMap((element) => element.getAnimations())
        .map((each) => each.finished),
    ).then(() => undefined),
  );
}

async function openHalfFilledForm(page: Page, kind: string, more = "") {
  await page.goto(`/src/playwright/messages/index.html?kind=${kind}${more}`);
  await page.getByLabel("Name").fill("Half a na");
  await page.getByRole("button", { name: "Save" }).click();
  const message = page.locator("[data-sonner-toast]");
  await expect(message).toHaveAttribute("data-mounted", "true");
  await haveArrived(message);
  return message;
}

function isInMessage(message: Locator) {
  return message.evaluate((element) =>
    element.contains(document.activeElement),
  );
}

// In steps, as time passes: the page gets its turn in between.
async function passTime(page: Page, seconds: number) {
  for (let i = 0; i < seconds * 2; i += 1) await page.clock.runFor(500);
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
        const message = await openHalfFilledForm(page, kind, "&goes");
        // Its time stands still until the page knows that the focus is there.
        await page.clock.pauseAt(await page.evaluate(() => Date.now() + 100));
        await tabIntoMessage(page, message);
        await expect(message).toHaveAttribute("data-expanded", "true");
        await passTime(page, 10);
        // Nor does a mouse that passes over it start its time again.
        await message.hover();
        await page.mouse.move(4, 4);
        await passTime(page, 10);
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
          await passTime(page, 10);
          await expect(message).toHaveCount(0, { timeout: 500 });
        }).toPass();
      });

      for (const key of ["Tab", "Shift+Tab"]) {
        test(`lets ${key} go round, back into the form`, async ({ page }) => {
          const message = await openHalfFilledForm(page, kind);
          await page.getByLabel("Name").focus();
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

test("goes from one message to the next, wherever on the page they show", async ({
  page,
}) => {
  await page.goto(
    "/src/playwright/messages/index.html?kind=dialog&offline=top",
  );
  await page.getByRole("button", { name: "Save" }).click();
  const messages = page.locator('[data-sonner-toast][data-mounted="true"]');
  await expect(messages).toHaveCount(2);
  await haveArrived(messages);

  const visited: string[] = [];
  for (let i = 0; i < 20; i += 1) {
    await page.keyboard.press("Tab");
    visited.push(
      await page.evaluate(() => {
        const list = document.activeElement?.closest("[data-sonner-toaster]");
        return list?.getAttribute("data-y-position") ?? "form";
      }),
    );
  }
  const round = visited.filter((at, i) => at !== visited[i - 1]);
  expect(round.slice(0, 4)).toEqual(["bottom", "top", "form", "bottom"]);
});

test("is reached from a hint that is open in the dialog, and leads back to it", async ({
  page,
}) => {
  const message = await openHalfFilledForm(page, "dialog-with-hint");
  await page.getByRole("button", { name: "Hint" }).click();
  const hint = page.getByRole("dialog").filter({ hasText: "Any name will do" });
  await expect(hint).toBeFocused();
  await tabIntoMessage(page, message);
  await page.keyboard.press("Shift+Tab");
  await expect(hint).toBeFocused();
  await expectFormAsLeft(page);
});

test("is reached while it still fades in", async ({ page }) => {
  await page.goto("/src/playwright/messages/index.html?kind=dialog");
  await page.addStyleTag({
    content: "[data-sonner-toast] { opacity: 0 !important }",
  });
  await page.getByRole("button", { name: "Save" }).click();
  const message = page.locator("[data-sonner-toast]");
  await expect(message).toHaveCount(1);
  await page.keyboard.press("Tab");
  expect(await isInMessage(message)).toBe(true);
});

test("is reached while a hint is open beside the focus", async ({ page }) => {
  const message = await openHalfFilledForm(page, "dialog-with-hint", "&quiet");
  const opensHint = page.getByRole("button", { name: "Hint" });
  await opensHint.click();
  await expect(page.getByText("Any name will do")).toBeVisible();
  await expect(opensHint).toBeFocused();
  await page.keyboard.press("Tab");
  expect(await isInMessage(message)).toBe(true);
  await page.keyboard.press("Shift+Tab");
  await expect(opensHint).toBeFocused();
});

test("stays while the focus is in it, also when another one goes", async ({
  page,
}) => {
  await page.clock.install();
  await page.goto(
    "/src/playwright/messages/index.html?kind=dialog&goes&offline=beside",
  );
  await page.getByRole("button", { name: "Save" }).click();
  const saved = page.locator("[data-sonner-toast]", { hasText: "Saved" });
  const offline = page.locator("[data-sonner-toast]", { hasText: "offline" });
  await expect(offline).toHaveAttribute("data-mounted", "true");
  await expect(saved).toHaveAttribute("data-mounted", "true");
  await page.clock.pauseAt(await page.evaluate(() => Date.now() + 100));
  await tabIntoMessage(page, saved);
  await expect(saved).toHaveAttribute("data-expanded", "true");

  await page.evaluate(() => window.dispatchEvent(new Event("online")));
  await expect(async () => {
    await passTime(page, 1);
    await expect(offline).toHaveCount(0, { timeout: 500 });
  }).toPass();
  await passTime(page, 10);
  await expect(saved).toHaveCount(1);
  expect(await isInMessage(saved)).toBe(true);
});

test("closed, leaves a long page where it was scrolled to", async ({
  page,
}) => {
  const message = await openHalfFilledForm(page, "page");
  const name = page.getByLabel("Name");
  await name.click();
  await page.evaluate(() => window.scrollTo(0, 2000));
  await message.getByRole("button", { name: "Close toast" }).click();
  await expect(message).toHaveCount(0);
  await expect(name).toBeFocused();
  expect(await page.evaluate(() => window.scrollY)).toBe(2000);
});

for (const kind of ["dialog", "page"]) {
  test(`pressed on a ${kind}, lets the next press go to another field`, async ({
    page,
  }) => {
    const message = await openHalfFilledForm(page, kind, "&note");
    await page.getByLabel("Name").click();
    for (const part of [
      message.getByText("Saved"),
      message.getByRole("button", { name: "Undo" }),
    ]) {
      await part.click();
      expect(await isInMessage(message)).toBe(true);
      await page.getByLabel("Note").click();
      await expect(page.getByLabel("Note")).toBeFocused();
      await page.keyboard.type("b");
    }
    await expect(page.getByLabel("Note")).toHaveValue("bb");
    await expect(page.getByLabel("Name")).toHaveValue("Half a na");
  });

  test(`pressed with a mouse on a ${kind}, still goes by itself`, async ({
    page,
  }) => {
    await page.clock.install();
    const message = await openHalfFilledForm(page, kind, "&goes");
    await page.clock.pauseAt(await page.evaluate(() => Date.now() + 100));
    await message.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByLabel("Undone")).toHaveText("1");
    // While the mouse is over it, it waits.
    await passTime(page, 10);
    await expect(message).toHaveCount(1);
    await page.mouse.move(4, 4);
    await expect(async () => {
      await passTime(page, 10);
      await expect(message).toHaveCount(0, { timeout: 500 });
    }).toPass();
    await expect(page.getByLabel("Open")).toHaveText("yes");
  });
}

for (const viewport of SIZES) {
  test(`is reached and left after a dialog inside the dialog has closed, at ${viewport.width} px`, async ({
    page,
  }) => {
    await page.setViewportSize(viewport);
    await page.goto(
      "/src/playwright/messages/index.html?kind=dialog-with-another",
    );
    await page.getByLabel("Name").fill("Half a na");
    await page.getByRole("button", { name: "Another" }).click();
    const inner = page.getByRole("dialog", { name: "Another one" });
    await expect(inner).toBeVisible();
    // Escape before the outer one knows of it would close that as well.
    await expect(page.locator('[role="dialog"]').first()).toHaveCSS(
      "pointer-events",
      "none",
    );
    await page.keyboard.press("Escape");
    await expect(page.getByLabel("Open")).toHaveText("yes");
    await expect(inner).toHaveCount(0);
    await expect(page.getByLabel("Open")).toHaveText("yes");

    await page.getByRole("button", { name: "Save" }).click();
    const message = page.locator("[data-sonner-toast]");
    await expect(message).toHaveAttribute("data-mounted", "true");
    await haveArrived(message);
    await tabIntoMessage(page, message);
    await page.keyboard.press("Escape");
    expect(await isInMessage(message)).toBe(false);
    await expectFormAsLeft(page);
  });
}

test("left with Escape, leads into the form though what had the focus is switched off", async ({
  page,
}) => {
  const message = await openHalfFilledForm(page, "dialog", "&once");
  await tabIntoMessage(page, message);
  const undo = message.getByRole("button", { name: "Undo" });
  for (let i = 0; i < 5; i += 1) {
    if (await undo.evaluate((it) => it === document.activeElement)) break;
    await page.keyboard.press("Tab");
  }
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Save" })).toBeDisabled();
  await page.keyboard.press("Escape");
  const isInForm = () =>
    page.evaluate(() =>
      Boolean(document.activeElement?.closest('[role="dialog"]')),
    );
  expect(await isInForm()).toBe(true);
  await page.keyboard.press("Tab");
  expect(await isInForm()).toBe(true);
  await expectFormAsLeft(page);
});
