import { expect, test } from "./fixtures";
import {
  markPhoneFindings,
  PHONE_READ_OPTIONS,
  PHONE_VIEWPORT,
  phoneLayoutProblems,
  readPhoneLayout,
} from "./phone-layout";

// The route crawl's phone check (phone-layout.ts), on pages made for it: what
// it must find, and what it must leave alone. They need no stack.

test.use({ viewport: PHONE_VIEWPORT });

// Standards mode, as the app's pages are: in quirks mode body is the page's
// scrolling box, and html's scrollWidth leaves out what overflows it.
const BASE = `<!doctype html>
<style>
  body { margin: 0; font: 16px/1.25 sans-serif; }
  button, a { display: inline-block; white-space: nowrap; }
</style>`;

const WIDE_PAGE = `${BASE}
<main style="padding: 16px">
  <div data-testid="too-wide" style="width: 600px; height: 20px">
    <div style="width: 580px; height: 10px">inside what sticks out</div>
  </div>
  <section class="hero">
    <div style="width: 500px; height: 10px"></div>
  </section>
  <p style="width: 100px">${"y".repeat(100)}</p>
  <div style="overflow-x: auto">
    <div style="width: 900px; height: 20px">in a box that scrolls sideways</div>
  </div>
  <div style="overflow: hidden">
    <div style="width: 800px; height: 20px">in a box that clips</div>
  </div>
  <div style="position: fixed; top: 0; left: 0; width: 700px; height: 10px"></div>
  <div style="position: relative; overflow: hidden; height: 30px">
    <div style="position: absolute; width: 750px; height: 10px"></div>
  </div>
  <div style="overflow: hidden; height: 30px">
    <div data-testid="escapes" style="position: absolute; left: 0; width: 650px; height: 10px"></div>
  </div>
</main>`;

const LONG_WORD = `${BASE}
<main style="padding: 16px">
  <p style="width: 200px">${"x".repeat(80)}</p>
</main>`;

// Fixed sizes, so where each control lands doesn't depend on a font.
const CONTROLS_PAGE = `${BASE}
<style>
  .row { display: flex; gap: 12px; }
  .row > * { flex: none; width: 120px; height: 32px; }
</style>
<main>
  <div class="row" data-testid="footer"
    style="margin-left: 48px; width: 342px; justify-content: flex-end; overflow-y: auto">
    <button>Simulate</button><button>Schedule Task</button><button>Start Task</button>
  </div>
  <div data-testid="card" style="width: 200px; overflow: hidden">
    <button style="width: 300px">Clipped by its card</button>
  </div>
  <a href="#" style="position: absolute; left: -500px; top: 0">Off the screen</a>
  <a href="#" style="position: fixed; right: -40px; top: 60px; width: 100px">Fixed past the edge</a>

  <div style="overflow: hidden">
    <div class="row" style="overflow-x: auto">
      <button>Chip one</button><button>Chip two</button><button>Chip three</button><button>Chip four</button>
    </div>
  </div>
  <div style="overflow-x: auto; width: 200px">
    <div style="width: 600px">
      <div data-testid="strip-card" style="width: 100px; overflow: hidden">
        <button style="width: 200px">Clipped inside a strip</button>
      </div>
    </div>
  </div>
  <div aria-roledescription="carousel">
    <div style="overflow: hidden">
      <div style="display: flex">
        <div aria-roledescription="slide" style="flex: none; width: 390px"><a href="#">First slide</a></div>
        <div aria-roledescription="slide" style="flex: none; width: 390px"><a href="#">Second slide</a></div>
      </div>
    </div>
  </div>
  <div aria-hidden="true"><button style="position: absolute; left: -100px">aria-hidden</button></div>
  <div inert><button style="position: absolute; left: -100px">Inert</button></div>
  <button style="position: absolute; left: -100px; opacity: 0">Transparent</button>
  <button style="position: absolute; left: -100px; visibility: hidden">Invisible</button>
  <a href="#main" style="position: absolute; left: -10px; width: 1px; height: 1px; overflow: hidden">Skip to content</a>
  <div style="height: 100px; overflow-y: auto">
    <div style="height: 300px"></div>
    <button>Scroll down to me</button>
  </div>
  <div style="height: 100px; overflow: hidden">
    <div style="height: 100%; overflow-y: auto">
      <div style="height: 300px"></div>
      <button>Scroll its box down to me</button>
    </div>
  </div>
  <div data-testid="short-frame" style="height: 100px; overflow: hidden">
    <div style="height: 300px; overflow-y: auto">
      <div style="height: 200px"></div>
      <button>Below a box that doesn't scroll</button>
    </div>
  </div>
  <div data-testid="top-heavy"
    style="height: 60px; overflow-y: auto; display: flex; flex-direction: column; justify-content: flex-end">
    <button style="flex: none; height: 40px">Pushed off the top</button>
    <button style="flex: none; height: 40px">Last one</button>
  </div>
  <p data-testid="truncating" style="width: 200px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis">
    <button style="display: block; width: 300px">A block in truncated text</button>
  </p>
  <div style="width: 200px; overflow: hidden; transform: scaleX(1.5); transform-origin: left top">
    <button style="width: 150px">Scaled with its box</button>
  </div>
  <div data-testid="strip-start" style="position: relative; margin-left: 50px; width: 200px; overflow-x: auto">
    <div style="width: 600px; height: 20px"></div>
    <button style="position: absolute; left: -30px; top: 0; width: 100px">Before the strip's start</button>
  </div>
  <div style="overflow-x: auto; width: 390px">
    <div style="overflow-y: auto; width: 600px; height: 40px">
      <button style="width: 100px; margin-left: 450px">Far along a strip</button>
    </div>
  </div>
  <div style="height: 100px; overflow-y: auto">
    <div style="overflow-x: auto; height: 300px">
      <div style="height: 250px"></div>
      <button>Far down a pane</button>
    </div>
  </div>
  <div data-testid="pane-frame" style="overflow: hidden; width: 390px">
    <div style="overflow-y: auto; width: 600px">
      <button style="width: 100px; margin-left: 350px">Past the screen in a pane</button>
    </div>
  </div>
  <div style="overflow-x: auto; width: 200px">
    <div style="overflow-x: auto; width: 300px">
      <div style="position: relative; width: 600px; height: 20px">
        <button style="position: absolute; left: 500px; width: 100px">Two strips deep</button>
      </div>
    </div>
  </div>
  <div data-testid="short-window" style="height: 100px; overflow: hidden">
    <div style="height: 300px; overflow-y: auto">
      <div style="height: 600px"></div>
      <button style="height: 32px">Past where its box scrolls</button>
    </div>
  </div>
  <div style="position: fixed; left: 0; bottom: 0; width: 600px; overflow-x: auto">
    <div style="position: relative; width: 900px; height: 20px">
      <button style="position: absolute; left: 800px; width: 100px">Past the screen in a wide bar</button>
    </div>
  </div>
  <div style="position: relative">
    <div style="overflow: hidden; width: 100px; height: 20px">
      <button style="position: absolute; top: 30px; left: 0">Escapes the clip</button>
    </div>
  </div>
  <p style="width: 150px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis">
    Read <a href="#">a link that the ellipsis cuts short</a>
  </p>
  <div data-testid="clip-200" style="width: 200px; overflow: hidden">
    <p style="width: 100px; white-space: nowrap; text-overflow: ellipsis">
      Read <a href="#" style="width: 300px">a link wider than both</a>
    </p>
  </div>
  <p style="position: absolute; left: 300px; top: 600px; width: 88px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis">
    Read <a href="#">a link that runs far past the screen's edge</a>
  </p>
</main>`;

// A control its card cuts off, in a strip the page has scrolled sideways to
// show that card.
const IN_A_SCROLLED_STRIP = `${BASE}
<main>
  <div style="height: 1500px"></div>
  <div data-testid="scrolled-strip" style="width: 200px; overflow-x: auto">
    <div style="position: relative; width: 1000px; height: 40px">
      <button style="position: absolute; left: 100px; width: 100px">Scrolled out to the left</button>
      <div data-testid="far-card" style="position: absolute; left: 500px; width: 100px; overflow: hidden">
        <button style="width: 200px">In a scrolled strip</button>
      </div>
    </div>
  </div>
  <div style="height: 1500px"></div>
</main>`;

// A control a box cuts off, far down the page, where scrolling it into view
// would also scroll its box sideways.
const CUT_OFF_BELOW = `${BASE}
<main>
  <div style="height: 1500px"></div>
  <div data-testid="card" style="width: 200px; overflow: hidden">
    <button style="margin-left: 150px; width: 100px">Half shown</button>
  </div>
  <div style="height: 1500px"></div>
</main>`;

test.describe("the route crawl's phone check", () => {
  test("names the outermost boxes that make a page scroll sideways", async ({
    page,
  }) => {
    await page.setContent(WIDE_PAGE);
    const layout = await page.evaluate(readPhoneLayout, PHONE_READ_OPTIONS);
    // The long word runs furthest, past every box.
    const [word, ...boxes] = layout.widening;
    expect(word.what).toBe(`p "${"y".repeat(39)}…"`);
    expect(Math.abs(word.right - layout.contentWidth)).toBeLessThanOrEqual(1);
    expect(boxes).toEqual([
      { what: 'div[data-testid="escapes"]', right: 650 },
      { what: 'div[data-testid="too-wide"]', right: 616 },
      { what: "div in section.hero", right: 516 },
    ]);
    expect(layout.cutOff).toEqual([]);
    expect(phoneLayoutProblems(layout).slice(1)).toEqual([
      `at 390 px wide it scrolls sideways to ${layout.contentWidth} px: div[data-testid="escapes"] reaches 650 px`,
      `at 390 px wide it scrolls sideways to ${layout.contentWidth} px: div[data-testid="too-wide"] reaches 616 px`,
      `at 390 px wide it scrolls sideways to ${layout.contentWidth} px: div in section.hero reaches 516 px`,
    ]);
  });

  test("names text that runs past its box and widens the page", async ({
    page,
  }) => {
    await page.setContent(LONG_WORD);
    const layout = await page.evaluate(readPhoneLayout, PHONE_READ_OPTIONS);
    expect(layout.widening.map(({ what }) => what)).toEqual([
      `p "${"x".repeat(39)}…"`,
    ]);
    expect(layout.contentWidth).toBeGreaterThan(PHONE_VIEWPORT.width);
    expect(
      Math.abs(layout.widening[0].right - layout.contentWidth),
    ).toBeLessThanOrEqual(1);
  });

  test("finds the controls the screen or a box cuts off, and passes those a person can scroll to or can't see", async ({
    page,
  }) => {
    await page.setContent(CONTROLS_PAGE);
    const layout = await page.evaluate(readPhoneLayout, PHONE_READ_OPTIONS);
    expect(layout.contentWidth).toBe(390);
    expect(layout.widening).toEqual([]);
    expect(
      layout.cutOff.map(({ what, by, side }) => `${what}, by ${by}, ${side}`),
    ).toEqual([
      'button "Simulate", by div[data-testid="footer"], left',
      'button "Clipped by its card", by div[data-testid="card"], right',
      'a "Off the screen", by the screen, left',
      'a "Fixed past the edge", by the screen, right',
      'button "Clipped inside a strip", by div[data-testid="strip-card"], right',
      `button "Below a box that doesn't scroll", by div[data-testid="short-frame"], bottom`,
      'button "Pushed off the top", by div[data-testid="top-heavy"], top',
      'button "A block in truncated text", by p[data-testid="truncating"], right',
      `button "Before the strip's start", by div[data-testid="strip-start"], left`,
      'button "Past the screen in a pane", by div[data-testid="pane-frame"], right',
      'button "Past where its box scrolls", by div[data-testid="short-window"], bottom',
      'button "Past the screen in a wide bar", by the screen, right',
      'a "a link wider than both", by div[data-testid="clip-200"], right',
    ]);
    expect(phoneLayoutProblems(layout)[0]).toBe(
      'at 390 px wide its button "Simulate" is cut off on the left, by div[data-testid="footer"]: ' +
        "it spans 6 to 126 px across, and that box shows 48 to 390 px",
    );
  });

  test("outlines what it found for the screenshot, scrolled down to it but not sideways", async ({
    page,
  }) => {
    await page.setContent(CUT_OFF_BELOW);
    const layout = await page.evaluate(readPhoneLayout, PHONE_READ_OPTIONS);
    expect(layout.cutOff.map(({ what }) => what)).toEqual([
      'button "Half shown"',
    ]);
    await page.evaluate(markPhoneFindings, PHONE_READ_OPTIONS);
    const button = page.getByRole("button", { name: "Half shown" });
    await expect(button).toBeInViewport({ ratio: 0.4 });
    await expect(button).toHaveCSS("outline-style", "solid");
    expect(
      await page.getByTestId("card").evaluate((card) => card.scrollLeft),
    ).toBe(0);

    // A strip a person can scroll keeps showing what it showed.
    await page.setContent(IN_A_SCROLLED_STRIP);
    const strip = page.getByTestId("scrolled-strip");
    await strip.evaluate((element) => {
      element.scrollLeft = 500;
    });
    const inStrip = await page.evaluate(readPhoneLayout, PHONE_READ_OPTIONS);
    expect(inStrip.cutOff.map(({ what, by }) => `${what}, by ${by}`)).toEqual([
      'button "In a scrolled strip", by div[data-testid="far-card"]',
    ]);
    await page.evaluate(markPhoneFindings, PHONE_READ_OPTIONS);
    await expect(
      page.getByRole("button", { name: "In a scrolled strip" }),
    ).toBeInViewport({ ratio: 0.4 });
    expect(await strip.evaluate((element) => element.scrollLeft)).toBe(500);
  });
});
