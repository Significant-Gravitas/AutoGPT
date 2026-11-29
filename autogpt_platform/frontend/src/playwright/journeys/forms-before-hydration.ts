import type {
  Browser,
  BrowserContext,
  Locator,
  Page,
  Request,
} from "@playwright/test";
import { randomBytes, randomInt } from "crypto";
import { JOURNEY_USER_AGENT } from "./user-agent";

// What can send a page's forms before its JavaScript has run: in the server's
// HTML a form has no submit handler, so a submit is the browser's own, a GET
// unless the form says POST, which puts every named field in the URL. The
// journey opens each page with JavaScript off, types a value of its own into
// every field a person can type in, sends each form the ways it can be sent,
// and finds where those values went.

type StorageState = Awaited<ReturnType<BrowserContext["storageState"]>>;

/**
 * Who sends a form: "a person" clicks its first enabled submit button, or
 * presses Enter in its only typed field when it has no submit button; "a
 * script" calls its submit(), as a password manager's auto-submit can, which
 * no disabled button stops.
 */
export type Sender = "a person" | "a script";

/** One form, as the journey found and sent it. */
export interface FormCheck {
  /** The page opened, and where it ended up before anything was typed. */
  path: string;
  landedOn: string;
  sentBy: Sender;
  /** Its fields, as "name (type)". */
  fields: string[];
  /** "refused": the browser's own checks refused the journey's values, so
   *  it can't tell where a person's would go. */
  outcome: "sent" | "not sendable" | "refused";
  /** Where sending it went, or why it was refused. */
  sentTo?: string;
  refusal?: string;
  /** The fields whose typed value reached a URL, and the first such URL. */
  leaked: { field: string; name: string | null; url: string }[];
}

export interface PageCheck {
  path: string;
  status: number | null;
  forms: FormCheck[];
}

interface Field {
  name: string | null;
  type: string;
}

const GOTO_TIMEOUT_MS = 30_000;
const SUBMIT_TIMEOUT_MS = 20_000;
const SUBMIT_SELECTOR =
  'button[type="submit"], button:not([type]), input[type="submit"], input[type="image"]';
// Inputs a person types into.
const TYPED_INPUTS = new Set([
  "text",
  "search",
  "email",
  "url",
  "tel",
  "password",
  "number",
]);
// The fields the browser counts to decide whether Enter sends a form that
// has no submit button: only when it has exactly one.
const BLOCKS_IMPLICIT_SUBMISSION = [
  'input:not([type]), input[type="text"]',
  ...[...TYPED_INPUTS]
    .filter((type) => type !== "text")
    .map((type) => `input[type="${type}"]`),
  'input[type="date"], input[type="month"], input[type="week"]',
  'input[type="time"], input[type="datetime-local"]',
].join(", ");

/** A browser context with JavaScript off, as `storageState`'s person. */
export async function contextWithoutJavaScript(
  browser: Browser,
  baseURL: string | undefined,
  storageState?: StorageState,
) {
  return browser.newContext({
    baseURL,
    javaScriptEnabled: false,
    storageState,
    userAgent: JOURNEY_USER_AGENT,
  });
}

/**
 * Opens `path` in `context` and checks each form in the server's HTML, each
 * sender from a fresh load of the page. A script sends only a form with a
 * named field a person types in, the ones it could put in a URL. Forms on a
 * page it was sent on to are checked once per test (`seen`), as every page a
 * visitor may not see shows the same sign-in form.
 */
export async function checkFormsOn(
  context: BrowserContext,
  path: string,
  seen: Set<string>,
): Promise<PageCheck> {
  const page = await context.newPage();
  try {
    const response = await page.goto(path, {
      waitUntil: "load",
      timeout: GOTO_TIMEOUT_MS,
    });
    const status = response?.status() ?? null;
    const landedOn = pathOf(page.url());
    const count = await page.locator("form").count();
    const forms: FormCheck[] = [];
    for (let index = 0; index < count; index++) {
      const fields = await fieldsOf(page.locator("form").nth(index));
      const key = `${new URL(page.url()).pathname} ${describe(fields).join(", ")}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const form = { context, path, index, landedOn };
      forms.push(await sendForm(form, "a person"));
      if (fields.some((field) => field.name && TYPED_INPUTS.has(field.type))) {
        forms.push(await sendForm(form, "a script"));
      }
    }
    return { path, status, forms };
  } finally {
    await page.close();
  }
}

interface FormToSend {
  context: BrowserContext;
  path: string;
  index: number;
  landedOn: string;
}

async function sendForm(
  { context, path, index, landedOn }: FormToSend,
  sentBy: Sender,
): Promise<FormCheck> {
  const page = await context.newPage();
  const requested: string[] = [];
  page.on("request", (request: Request) => requested.push(request.url()));
  try {
    await page.goto(path, { waitUntil: "load", timeout: GOTO_TIMEOUT_MS });
    const form = page.locator("form").nth(index);
    const check = {
      path,
      landedOn,
      sentBy,
      fields: describe(await fieldsOf(form)),
    };
    const typed = await typeIntoEveryField(form);
    const send =
      sentBy === "a script"
        ? () => submitFromAScript(form)
        : await howAPersonCanSend(form);
    if (!send) return { ...check, outcome: "not sendable", leaked: [] };
    const refusal = sentBy === "a person" ? await whyItRefuses(form) : null;
    if (refusal) return { ...check, outcome: "refused", refusal, leaked: [] };
    await sendAndLand(page, send);
    const urls = [page.url(), ...requested];
    return {
      ...check,
      outcome: "sent",
      sentTo: pathOf(page.url()),
      leaked: typed.flatMap(({ field, name, value }) => {
        const url = urls.find((candidate) => holds(candidate, value));
        return url ? [{ field, name, url: pathOf(url) }] : [];
      }),
    };
  } finally {
    await page.close();
  }
}

async function sendAndLand(page: Page, send: () => Promise<void>) {
  const navigation = page.waitForRequest(
    (request) =>
      request.isNavigationRequest() && request.frame() === page.mainFrame(),
    { timeout: SUBMIT_TIMEOUT_MS },
  );
  // The page that replaces the form's: "load" alone is already true of the
  // form's own page, while what it sent is still on its way.
  const committed = page.waitForEvent("framenavigated", {
    predicate: (frame) => frame === page.mainFrame(),
    timeout: SUBMIT_TIMEOUT_MS,
  });
  await send();
  await navigation;
  await committed;
  await page.waitForLoadState("load", { timeout: GOTO_TIMEOUT_MS });
}

async function fieldsOf(form: Locator): Promise<Field[]> {
  return form.evaluate((element) =>
    Array.from((element as HTMLFormElement).elements).map((field) => ({
      name: field.getAttribute("name"),
      type:
        field instanceof HTMLInputElement
          ? field.type
          : field.tagName.toLowerCase(),
    })),
  );
}

function describe(fields: Field[]) {
  return fields.map(({ name, type }) => `${name ?? "(no name)"} (${type})`);
}

// A value of its own in every visible field a person types in, valid for the
// field's type so the browser's own checks let the form go.
async function typeIntoEveryField(form: Locator) {
  const typed: { field: string; name: string | null; value: string }[] = [];
  for (const field of await form.locator("input, textarea").all()) {
    if (!(await field.isVisible()) || !(await field.isEditable())) continue;
    const type = await field.evaluate((element) =>
      element instanceof HTMLInputElement ? element.type : "textarea",
    );
    if (type !== "textarea" && !TYPED_INPUTS.has(type)) continue;
    const marker = uniqueMarker(type);
    await field.fill(valueFor(type, marker));
    const name = await field.getAttribute("name");
    typed.push({
      field: `${name ?? "(no name)"} (${type})`,
      name,
      value: marker,
    });
  }
  return typed;
}

/**
 * How a person sends `form`: its first enabled submit button, or Enter in its
 * only typed field when it has no submit button. Null when nothing they do
 * sends it: every submit button is disabled (Enter then sends nothing either),
 * or Enter has several fields to count.
 */
async function howAPersonCanSend(form: Locator) {
  const buttons = await form.locator(SUBMIT_SELECTOR).all();
  for (const button of buttons) {
    if ((await button.isVisible()) && (await button.isEnabled())) {
      return () => button.click();
    }
  }
  if (buttons.length > 0) return null;
  const blocking = form.locator(BLOCKS_IMPLICIT_SUBMISSION);
  if ((await blocking.count()) !== 1) return null;
  const field = blocking.first();
  if (!(await field.isVisible())) return null;
  return () => field.press("Enter");
}

// The form's own submit(), even if a field named "submit" hides it.
async function submitFromAScript(form: Locator) {
  await form.evaluate((element) =>
    HTMLFormElement.prototype.submit.call(element),
  );
}

// What the browser's own checks (required, type, pattern) say about the
// journey's values, or null when they let the form go.
async function whyItRefuses(form: Locator) {
  return form.evaluate((element) => {
    const invalid = Array.from((element as HTMLFormElement).elements).filter(
      (field): field is HTMLInputElement =>
        field instanceof HTMLInputElement && !field.checkValidity(),
    );
    if (invalid.length === 0) return null;
    return invalid
      .map((field) => `${field.name || field.type}: ${field.validationMessage}`)
      .join("; ");
  });
}

function uniqueMarker(type: string) {
  const digits = type === "number" || type === "tel";
  return digits
    ? String(randomInt(100_000_000, 1_000_000_000))
    : `typed${randomBytes(6).toString("hex")}`;
}

function valueFor(type: string, marker: string) {
  if (type === "email") return `${marker}@example.com`;
  if (type === "url") return `https://example.com/${marker}`;
  if (type === "password") return `${marker}-Aa1!`;
  return marker;
}

function holds(url: string, marker: string) {
  if (url.includes(marker)) return true;
  try {
    return decodeURIComponent(url.replace(/\+/g, " ")).includes(marker);
  } catch {
    return false;
  }
}

function pathOf(url: string) {
  const { pathname, search, hash } = new URL(url);
  return `${pathname}${search}${hash}`;
}
