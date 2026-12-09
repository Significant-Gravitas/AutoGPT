import { describe, expect, it, vi } from "vitest";
import { LOCALE_COOKIE_NAME, setLocaleCookie } from "@/lib/i18n/cookie";

describe("setLocaleCookie", () => {
  it("writes a cookie scoped to the whole app", () => {
    const original = document.cookie;
    document.cookie = "";

    setLocaleCookie("es");

    expect(document.cookie).toContain(LOCALE_COOKIE_NAME + "=es");
    expect(document.cookie).toContain("path=/");
    expect(document.cookie).toContain("samesite=lax");

    document.cookie = original;
  });

  it("falls back to en for an unknown locale", () => {
    const original = document.cookie;
    document.cookie = "";

    setLocaleCookie("fr" as never);

    expect(document.cookie).toContain(LOCALE_COOKIE_NAME + "=en");

    document.cookie = original;
  });
});
