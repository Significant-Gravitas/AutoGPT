import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { sharedPagePolicy } from "../page-policy";

const UPLOAD = "/store/submissions/media/user-1/images/a1b2.png";
const ON_DISK = "/store/media/user-1/images/a1b2.png";
const SHARED_FILE =
  "/api/proxy/api/public/shared/chats/token/files/id/download";

beforeEach(() => {
  vi.stubEnv("BETTER_AUTH_URL", "");
  vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "");
});

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("sharedPagePolicy", () => {
  it.each([
    {
      setup: "hosted",
      site: "https://app.example.com",
      api: "https://api.example.com/api",
      uploads: [
        `https://app.example.com/api${UPLOAD}`,
        `https://api.example.com/api${UPLOAD}`,
      ],
    },
    {
      setup: "compose",
      site: "http://localhost:3000",
      api: "http://localhost:8006/api",
      uploads: [
        `http://localhost:8006/api${ON_DISK}`,
        `http://localhost:3000/api/proxy/api${ON_DISK}`,
      ],
    },
    {
      setup: "single container",
      site: "https://home.example.com",
      api: "/_agpt/api",
      uploads: [`https://home.example.com/_agpt/api${ON_DISK}`],
    },
    {
      setup: "API in a folder",
      site: "https://app.example.com",
      api: "https://api.example.com/platform/api",
      uploads: [`https://api.example.com/platform/api${ON_DISK}`],
    },
  ])("allows what a shared page shows: $setup", ({ site, api, uploads }) => {
    vi.stubEnv("NEXT_PUBLIC_AGPT_SERVER_URL", api);
    const policy = sharedPagePolicy(new URL(site).host);

    for (const url of [
      ...uploads,
      `${site}${SHARED_FILE}`,
      `${site}/autogpt-characters/v1.1/otto/neutral/128.webp`,
      `${site}/_next/image?url=%2Fexperts%2Fa.png&w=96&q=75`,
      `${site}/integrations/github.png`,
      "data:image/png;base64,AAAA",
      `blob:${site}/id`,
    ]) {
      expect(allows(policy, site, url), url).toBe(true);
    }
    for (const url of [
      `${site}/anything`,
      `${site}/api/auth/anything`,
      `${site}/api/proxy/api/library/agents`,
      `${site}/api/store/skills/a/files/b.png`,
      `${new URL(uploads[0]).origin}/docs`,
      "https://pictures.example/a.png",
      "https://pictures.example/favicon.ico",
      "https://storage.googleapis.com/bucket/a.png",
    ]) {
      expect(allows(policy, site, url), url).toBe(false);
    }
  });

  it("names the site as it's set up too, for a proxy that changes the host", () => {
    vi.stubEnv("BETTER_AUTH_URL", "https://app.example.com");
    const policy = sharedPagePolicy("127.0.0.1:3001");
    const site = "https://app.example.com";

    expect(allows(policy, site, `${site}${SHARED_FILE}`)).toBe(true);
  });

  it.each(["a.example; script-src *", "a.example b.example", "*", "", null])(
    "adds nothing for a host that isn't one: %s",
    (host) => {
      const directives = sharedPagePolicy(host).split("; ");

      expect(directives).toHaveLength(2);
      expect(directives[1]).not.toMatch(/ \*|b\.example/);
    },
  );
});

// As a browser matches an address with an image source: the scheme (the page's
// own when the source has none), the host, and the path, a prefix when it ends
// in a slash.
function allows(policy: string, site: string, url: string): boolean {
  const images = policy.split("; ").find((rule) => rule.startsWith("img-src "));
  return (images?.split(" ").slice(1) ?? []).some((source) => {
    if (source.endsWith(":")) return url.startsWith(source);
    const full = source.includes("://")
      ? source
      : `${new URL(site).protocol}//${source}`;
    const [allowed, asked] = [new URL(full), new URL(url)];
    return (
      allowed.origin === asked.origin &&
      (allowed.pathname.endsWith("/")
        ? asked.pathname.startsWith(allowed.pathname)
        : asked.pathname === allowed.pathname)
    );
  });
}
