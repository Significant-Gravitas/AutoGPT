import type { BrowserContext, Page } from "@playwright/test";
import { expect } from "@playwright/test";
import { COOKIEBOT_SCRIPT_URL } from "../../services/consent/cookiebot";
import { PW_COOKIEBOT_COOKIE } from "../../services/consent/pw-cookiebot";

// A domain group id for the journeys, which only a `NEXT_PUBLIC_PW_TEST=true`
// build takes from the cookie (services/consent/pw-cookiebot.ts).
const DOMAIN_GROUP_ID = "6c00c0de-0000-4000-8000-00000000c0de";

export interface Answer {
  preferences: boolean;
  statistics: boolean;
  marketing: boolean;
}

interface StubConfig {
  /** The banner's version: an answer stored under an older one is asked again. */
  version: number;
  /** The visitor is outside every region the configuration asks in. */
  outsideRegions: boolean;
}

/**
 * Stands in for Cookiebot, the third party the platform loads uc.js from,
 * keeping its contract (https://www.cookiebot.com/en/developer/):
 *
 * - The answer lives in the `CookieConsent` cookie, an object literal with a
 *   `stamp`, the four categories, `method`, the banner `ver`, `utc` (when it
 *   was given) and `region`; or `-1` for a visitor outside every region the
 *   configuration asks in, who is never asked and allowed everything.
 * - uc.js exposes `window.Cookiebot`: `consent`, `consented`, `declined`,
 *   `hasResponse`, `renew()` (shows the banner again) and
 *   `submitCustomConsent()`.
 * - With an answer stored, it fires CookiebotOnLoad, CookiebotOnConsentReady
 *   and CookiebotOnAccept or CookiebotOnDecline as it loads; without one it
 *   shows its banner (CookiebotOnDialogInit, CookiebotOnDialogDisplay) and has
 *   no response until the visitor answers.
 * - An answer stored under an older banner version is asked again:
 *   `hasResponse` is false and the old cookie stays until the visitor answers.
 * - An answer writes the cookie (a new stamp, `utc` now) and fires
 *   CookiebotOnConsentReady and CookiebotOnAccept or CookiebotOnDecline.
 *
 * The banner is a plain dialog: Deny, Allow selection with the three boxes,
 * and Allow all, as Cookiebot's own shows them.
 */
export async function installCookiebot(
  context: BrowserContext,
  baseURL: string,
  options: Partial<StubConfig> = {},
) {
  const config: StubConfig = { version: 1, outsideRegions: false, ...options };
  await context.addCookies([
    { name: PW_COOKIEBOT_COOKIE, value: DOMAIN_GROUP_ID, url: baseURL },
  ]);
  await context.route(`${COOKIEBOT_SCRIPT_URL}*`, (route) =>
    route.fulfill({
      contentType: "text/javascript",
      body: `(${cookiebot.toString()})(${JSON.stringify(config)});`,
    }),
  );
  return {
    /** A new banner version from the next page load on: answers are asked again. */
    askAgain() {
      config.version += 1;
    },
  };
}

/** Waits for the banner, which asks a visitor with no answer it accepts. */
export async function expectBannerAsking(page: Page) {
  await expect(
    page.getByRole("dialog", { name: "Cookie consent" }),
  ).toBeVisible();
}

/**
 * Waits for Cookiebot to answer for a visitor outside every region it asks
 * in: once uc.js has loaded it stores `-1`, with no banner to wait for.
 */
export async function expectAnsweredOutsideRegions(page: Page) {
  await expect
    .poll(() => storedStamp(page), {
      message: "Cookiebot storing -1 for a visitor outside every region",
    })
    .toBe("-1");
}

/**
 * Answers the banner as a person would, waits for Cookiebot to store it, and
 * returns when it was given (the cookie's `utc`).
 */
export async function answerBanner(page: Page, answer: Answer) {
  const banner = page.getByRole("dialog", { name: "Cookie consent" });
  await expect(banner).toBeVisible();
  const before = await storedStamp(page);
  if (answer.preferences && answer.statistics && answer.marketing) {
    await banner.getByRole("button", { name: "Allow all" }).click();
  } else if (!answer.preferences && !answer.statistics && !answer.marketing) {
    await banner.getByRole("button", { name: "Deny" }).click();
  } else {
    for (const category of [
      "preferences",
      "statistics",
      "marketing",
    ] as const) {
      await banner
        .getByRole("checkbox", { name: capitalize(category) })
        .setChecked(answer[category]);
    }
    await banner.getByRole("button", { name: "Allow selection" }).click();
  }
  await expect
    .poll(() => storedStamp(page), { message: "Cookiebot storing the answer" })
    .not.toEqual(before);
  const utc = /[{,]utc:(\d+)[,}]/.exec(
    decodeURIComponent((await storedStamp(page)) ?? ""),
  )?.[1];
  if (!utc) throw new Error("Cookiebot stored an answer without its time");
  return Number(utc);
}

/** Opens Settings, Account and its privacy choices, which asks again. */
export async function openCookieSettings(page: Page) {
  await page.goto("/settings/account");
  await page.getByRole("button", { name: "Your privacy choices" }).click();
}

async function storedStamp(page: Page) {
  const cookies = await page.context().cookies();
  return cookies.find(({ name }) => name === "CookieConsent")?.value ?? null;
}

function capitalize(word: string) {
  return word[0].toUpperCase() + word.slice(1);
}

// The uc.js stand-in, run in the page as written here.
function cookiebot(config: StubConfig) {
  const COOKIE = "CookieConsent";
  const categories = ["preferences", "statistics", "marketing"] as const;
  type Choice = Record<(typeof categories)[number], boolean>;
  const ALL: Choice = { preferences: true, statistics: true, marketing: true };
  const NONE: Choice = {
    preferences: false,
    statistics: false,
    marketing: false,
  };

  function readCookie(): string | null {
    const prefix = `${COOKIE}=`;
    const part = document.cookie
      .split(";")
      .map((entry) => entry.trim())
      .find((entry) => entry.startsWith(prefix));
    return part ? decodeURIComponent(part.slice(prefix.length)) : null;
  }

  function readStored(): { choice: Choice; current: boolean } | null {
    const value = readCookie();
    if (value === "-1") return { choice: ALL, current: true };
    if (!value || !value.startsWith("{")) return null;
    const granted = (key: string) =>
      new RegExp(`[{,]${key}:true[,}]`).test(value);
    const version = Number(/[{,]ver:(\d+)[,}]/.exec(value)?.[1] ?? 0);
    return {
      choice: {
        preferences: granted("preferences"),
        statistics: granted("statistics"),
        marketing: granted("marketing"),
      },
      current: version >= config.version,
    };
  }

  function writeCookie(value: string) {
    document.cookie = `${COOKIE}=${encodeURIComponent(value)}; path=/; max-age=31536000; SameSite=Lax`;
  }

  function fire(name: string) {
    window.dispatchEvent(new Event(name));
  }

  const api = {
    consent: { necessary: true, ...NONE, stamp: "0" },
    consented: false,
    declined: false,
    hasResponse: false,
    renew: () => show(),
    show: () => show(),
    hide: () => hide(),
    submitCustomConsent: (
      preferences: boolean,
      statistics: boolean,
      marketing: boolean,
    ) => submit({ preferences, statistics, marketing }),
  };

  function apply(choice: Choice, stamp: string) {
    api.consent = { necessary: true, ...choice, stamp };
    api.hasResponse = true;
    api.consented = choice.preferences || choice.statistics || choice.marketing;
    api.declined = !api.consented;
  }

  function announce() {
    fire("CookiebotOnConsentReady");
    fire(api.consented ? "CookiebotOnAccept" : "CookiebotOnDecline");
  }

  function submit(choice: Choice) {
    const stamp = `stub-${Math.random().toString(36).slice(2)}`;
    const fields = categories.map(
      (category) => `${category}:${choice[category]}`,
    );
    writeCookie(
      `{stamp:'${stamp}',necessary:true,${fields.join(",")},method:'explicit',ver:${config.version},utc:${Date.now()},region:'de'}`,
    );
    apply(choice, stamp);
    hide();
    announce();
  }

  function hide() {
    document.getElementById("CybotCookiebotDialog")?.remove();
  }

  function show() {
    hide();
    const dialog = document.createElement("div");
    dialog.id = "CybotCookiebotDialog";
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-label", "Cookie consent");
    dialog.style.cssText =
      "position:fixed;right:8px;bottom:8px;z-index:2147483647;background:#fff;border:1px solid #888;padding:8px;font:14px sans-serif";
    const boxes = categories.map((category) => {
      const label = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = api.hasResponse && api.consent[category];
      label.append(box, category[0].toUpperCase() + category.slice(1));
      dialog.append(label);
      return box;
    });
    const button = (text: string, choose: () => Choice) => {
      const element = document.createElement("button");
      element.type = "button";
      element.textContent = text;
      element.addEventListener("click", () => submit(choose()));
      dialog.append(element);
    };
    button("Deny", () => NONE);
    button("Allow selection", () => ({
      preferences: boxes[0].checked,
      statistics: boxes[1].checked,
      marketing: boxes[2].checked,
    }));
    button("Allow all", () => ALL);
    document.body.append(dialog);
    fire("CookiebotOnDialogInit");
    fire("CookiebotOnDialogDisplay");
  }

  Object.assign(window, { Cookiebot: api, CookieConsent: api });
  const stored = readStored();
  if (stored?.current) {
    apply(stored.choice, readCookie() === "-1" ? "-1" : "stored");
    fire("CookiebotOnLoad");
    announce();
  } else if (!stored && config.outsideRegions) {
    writeCookie("-1");
    apply(ALL, "-1");
    fire("CookiebotOnLoad");
    announce();
  } else {
    // Nothing stored, or an answer this banner version no longer accepts,
    // which stays stored until the visitor answers again.
    fire("CookiebotOnLoad");
    if (document.body) show();
    else document.addEventListener("DOMContentLoaded", show);
  }
}
