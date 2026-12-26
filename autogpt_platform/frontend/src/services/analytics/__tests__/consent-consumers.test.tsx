import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  answerCookiebot,
  configureCookiebot,
  installCookiebot,
  removeCookiebot,
} from "@/tests/integrations/cookiebot";
import { ConsentWithdrawalReload } from "@/services/consent/ConsentWithdrawalReload";
import { SetupAnalytics } from "../index";

// Every src the page ever mounted, which is what next/script starts loading;
// unmounting the element afterwards does not call that back.
const mounted = vi.hoisted(() => ({ srcs: [] as string[] }));
vi.mock("next/script", async () => {
  const { useEffect } = await import("react");
  return {
    default: function Script({
      id,
      src,
      strategy,
      dangerouslySetInnerHTML: inline,
      onLoad: _onLoad,
      ...attributes
    }: {
      id?: string;
      src?: string;
      strategy?: string;
      dangerouslySetInnerHTML?: { __html?: string };
      onLoad?: unknown;
    }) {
      useEffect(() => {
        if (src) mounted.srcs.push(src);
      }, [src]);
      return (
        <div
          data-testid={`script:${id ?? src}`}
          data-src={src}
          data-strategy={strategy}
          data-inline={inline?.__html}
          {...attributes}
        />
      );
    },
  };
});

// The root layout re-renders on client navigation only through usePathname,
// and Next writes the new URL to history in an insertion effect after that render.
const route = vi.hoisted(() => ({
  url: "/",
  listeners: new Set<() => void>(),
}));
vi.mock("next/navigation", async () => {
  const { useInsertionEffect, useSyncExternalStore } = await import("react");
  function useRouteURL() {
    return useSyncExternalStore(
      (listener) => {
        route.listeners.add(listener);
        return () => route.listeners.delete(listener);
      },
      () => route.url,
    );
  }
  return {
    usePathname: () => {
      const url = useRouteURL();
      useInsertionEffect(() => setBrowserURL(url), [url]);
      return new URL(url, "https://platform.agpt.co").pathname;
    },
    useSearchParams: () =>
      new URLSearchParams(
        new URL(useRouteURL(), "https://platform.agpt.co").search,
      ),
  };
});

const GA = { gaId: "G-TEST" };
const DATAFAST_SRC = "https://datafa.st/js/script.js";

function queryScript(name: string) {
  return screen.queryByTestId(`script:${name}`);
}

beforeEach(() => {
  mounted.srcs.length = 0;
  vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
  vi.stubEnv("NEXT_PUBLIC_COOKIEBOT_CBID", "");
});

afterEach(() => {
  removeCookiebot();
  setBrowserURL("/");
  route.url = "/";
  // An own property, so deleting it gives the document its own getter back.
  Reflect.deleteProperty(document, "referrer");
  vi.unstubAllEnvs();
});

function setPage(path: string, referrer: string) {
  setBrowserURL(path);
  route.url = path;
  Object.defineProperty(document, "referrer", {
    configurable: true,
    value:
      referrer &&
      (referrer.startsWith("http")
        ? referrer
        : `https://platform.agpt.co${referrer}`),
  });
}

function navigate(path: string) {
  act(() => {
    route.url = path;
    route.listeners.forEach((listener) => listener());
  });
}

function setBrowserURL(path: string) {
  const { happyDOM } = window as unknown as {
    happyDOM?: { setURL: (url: string) => void };
  };
  happyDOM?.setURL(`https://platform.agpt.co${path}`);
}

describe("without NEXT_PUBLIC_COOKIEBOT_CBID", () => {
  it("loads no analytics, even for a browser holding an old answer", () => {
    installCookiebot({ statistics: true, marketing: true });

    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);

    expect(queryScript("_custom-ga")).toBeNull();
    expect(queryScript(DATAFAST_SRC)).toBeNull();
  });

  it("keeps the Google tag off locally even for an opted-in browser", () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "LOCAL");
    installCookiebot({ statistics: true });

    render(<SetupAnalytics host="localhost:3000" ga={GA} />);

    expect(queryScript("_custom-ga")).toBeNull();
  });
});

describe("with NEXT_PUBLIC_COOKIEBOT_CBID", () => {
  beforeEach(() => {
    configureCookiebot();
  });

  it("loads the Google tag on production before the visitor answers", () => {
    installCookiebot();

    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);

    expect(queryScript("_custom-ga")).not.toBeNull();
    expect(queryScript(DATAFAST_SRC)).toBeNull();
  });

  it("sends the answer to the Google tag as a Consent Mode update", () => {
    installCookiebot();
    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);

    act(() => answerCookiebot({ statistics: true }));

    const dataLayer = (window as unknown as { dataLayer?: IArguments[] })
      .dataLayer;
    expect(dataLayer?.map((entry) => Array.from(entry))).toContainEqual([
      "consent",
      "update",
      {
        analytics_storage: "granted",
        ad_storage: "denied",
        ad_user_data: "denied",
        ad_personalization: "denied",
        functionality_storage: "denied",
        personalization_storage: "denied",
      },
    ]);
    delete (window as unknown as { dataLayer?: unknown }).dataLayer;
  });

  it("starts DataFast when the visitor accepts, without a reload", () => {
    installCookiebot();
    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);
    expect(queryScript(DATAFAST_SRC)).toBeNull();

    act(() => answerCookiebot({ statistics: true }));

    expect(queryScript(DATAFAST_SRC)).not.toBeNull();
  });

  it("loads the Google tag locally once the visitor accepts statistics", () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "LOCAL");
    installCookiebot();
    render(<SetupAnalytics host="localhost:3000" ga={GA} />);
    expect(queryScript("_custom-ga")).toBeNull();

    act(() => answerCookiebot({ marketing: true }));
    expect(queryScript("_custom-ga")).toBeNull();

    act(() => answerCookiebot({ statistics: true }));
    expect(queryScript("_custom-ga")).not.toBeNull();
  });

  it("holds DataFast back on a page whose URL holds a credential, and loads it on the next page", () => {
    installCookiebot({ statistics: true });
    setPage("/reset-password?token=one-time-link-value", "");
    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);
    expect(queryScript(DATAFAST_SRC)).toBeNull();
    // Held from the first commit: a mount starts the load whatever follows.
    expect(mounted.srcs).not.toContain(DATAFAST_SRC);

    navigate("/marketplace");

    expect(queryScript(DATAFAST_SRC)).not.toBeNull();
  });

  it("holds DataFast back for a whole page load whose referrer holds a credential", () => {
    installCookiebot({ statistics: true });
    setPage("/login", "/link/one-time-link-value");
    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);

    // An in-app navigation keeps the document's referrer.
    navigate("/marketplace");

    expect(queryScript(DATAFAST_SRC)).toBeNull();
  });

  it("loads DataFast once the page has stripped the credential from its query", () => {
    installCookiebot({ statistics: true });
    // The Briefing footer's one-click preference link (generate_preference_link).
    setPage("/settings/account?f=digest_off&t=one-time-link-value", "");
    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);
    expect(queryScript(DATAFAST_SRC)).toBeNull();

    // The page applies the choice and drops the token with
    // `router.replace(pathname)`, so only the query changes.
    navigate("/settings/account");

    expect(queryScript(DATAFAST_SRC)).not.toBeNull();
  });

  // A chat's `sessionId` is masked for PostHog and the Google tag, which send
  // the URL itself; DataFast's gate reads it as the chat id it is.
  it.each([
    ["/copilot?sessionId=chat-1", "", true],
    ["/home?sessionId=chat-1", "", true],
    ["/marketplace", "/copilot?sessionId=chat-1", true],
    ["/copilot?sessionId=chat-1&token=one-time-link-value", "", false],
    // Only the browser sees a fragment, which is why the check runs there.
    ["/auth/callback#access_token=one-time-link-value", "", false],
    ["/marketplace", "https://other.site/copilot?sessionId=chat-1", false],
  ])("loads DataFast on %s after %s: %s", (path, referrer, loads) => {
    installCookiebot({ statistics: true });
    setPage(path, referrer);
    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);

    expect(queryScript(DATAFAST_SRC) !== null).toBe(loads);
    expect(mounted.srcs.includes(DATAFAST_SRC)).toBe(loads);
  });
});

describe("Google tag IDs", () => {
  beforeEach(() => {
    configureCookiebot();
    installCookiebot({ statistics: true, marketing: true });
  });

  it("loads no Google tag when neither a GA nor a Google Ads ID is set", () => {
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_ID", "");

    render(<SetupAnalytics host="platform.agpt.co" ga={{ gaId: "" }} />);

    expect(queryScript("_custom-ga")).toBeNull();
    expect(queryScript("_custom-ga-init")).toBeNull();
  });

  it("configures only Google Ads when the GA ID is not set", () => {
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_ID", "AW-TEST");

    render(<SetupAnalytics host="platform.agpt.co" ga={{ gaId: "" }} />);

    const init = queryScript("_custom-ga-init")?.getAttribute("data-inline");
    expect(queryScript("_custom-ga")).not.toBeNull();
    expect(init).toContain(`gtag('config', "AW-TEST"`);
    expect(init).not.toContain(`gtag('config', ""`);
  });

  it("configures the GA property it is given", () => {
    vi.stubEnv("NEXT_PUBLIC_GOOGLE_ADS_ID", "");

    render(<SetupAnalytics host="platform.agpt.co" ga={GA} />);

    const init = queryScript("_custom-ga-init")?.getAttribute("data-inline");
    expect(init).toContain(`gtag('config', "G-TEST"`);
  });
});

describe("ConsentWithdrawalReload", () => {
  const reload = vi.fn<() => void>();

  beforeEach(() => {
    configureCookiebot();
    reload.mockReset();
    vi.spyOn(window.location, "reload").mockImplementation(() => reload());
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("reloads when a granted category is taken back", () => {
    installCookiebot({ statistics: true, marketing: true });
    render(<ConsentWithdrawalReload />);

    act(() => answerCookiebot({ statistics: true }));

    expect(reload).toHaveBeenCalledOnce();
  });

  it("does not reload when Cookiebot invalidates a stale granting cookie, only on the visitor's reply", () => {
    const stale =
      "{stamp:'abc',necessary:true,preferences:false,statistics:true,marketing:false,method:'explicit',ver:1,utc:1,region:'de'}";
    document.cookie = `CookieConsent=${encodeURIComponent(stale)}; Path=/`;
    render(<ConsentWithdrawalReload />);

    act(() => {
      installCookiebot();
      window.dispatchEvent(new Event("CookiebotOnLoad"));
    });

    expect(reload).not.toHaveBeenCalled();

    act(() => answerCookiebot({}));

    expect(reload).toHaveBeenCalledOnce();
  });

  it("does not reload when only preferences are taken back", () => {
    installCookiebot({ statistics: true, preferences: true });
    render(<ConsentWithdrawalReload />);

    act(() => answerCookiebot({ statistics: true }));

    expect(reload).not.toHaveBeenCalled();
  });

  it("does not reload when the visitor grants more, or repeats the same answer", () => {
    installCookiebot();
    render(<ConsentWithdrawalReload />);

    act(() => answerCookiebot({ statistics: true }));
    act(() => answerCookiebot({ statistics: true }));
    act(() => answerCookiebot({ statistics: true, marketing: true }));

    expect(reload).not.toHaveBeenCalled();
  });
});
