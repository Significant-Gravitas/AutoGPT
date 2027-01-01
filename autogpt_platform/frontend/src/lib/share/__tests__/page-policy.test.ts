import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { sharedPagePolicy } from "../page-policy";

const UPLOAD = "/store/submissions/media/user-1/images/a1b2.png";
const ON_DISK = "/store/media/user-1/images/a1b2.png";
const SHARED_FILE =
  "/api/proxy/api/public/shared/chats/token/files/id/download";

beforeEach(() => {
  vi.stubEnv("BETTER_AUTH_URL", "");
  vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "");
  vi.stubEnv("NEXT_PUBLIC_AGPT_SERVER_URL", "");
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

  it("needs no place for the uploads of an install with one bucket", () => {
    // Their address is the storage host's, so a shared page shows the default
    // picture for an expert and a link in an output (`media-sources.ts`).
    const upload = "https://storage.googleapis.com/uploads/users/user-1/a.png";
    const site = "https://app.example.com";

    expect(allows(sharedPagePolicy(new URL(site).host), site, upload)).toBe(
      false,
    );
  });

  it("names no bucket anyone could have on the storage host", () => {
    const paths = sourcesOf(sharedPagePolicy("app.example.com"), "img-src")
      .filter((source) => URL.canParse(source))
      .map((source) => new URL(source))
      .filter(({ host }) => host === "storage.googleapis.com")
      .map(({ pathname }) => pathname);

    expect(paths).toHaveLength(1);
    // One exact address: a slash at the end would allow all that's under it.
    expect(paths[0]).toMatch(/^\/[^/]+$/);
    // https://cloud.google.com/storage/docs/buckets#naming
    expect(paths[0].slice(1)).not.toMatch(/^[a-z0-9][a-z0-9._-]+[a-z0-9]$/);
  });

  it("names the site as it's set up too, for a proxy that changes the host", () => {
    vi.stubEnv("BETTER_AUTH_URL", "https://app.example.com");
    const policy = sharedPagePolicy("127.0.0.1:3001");
    const site = "https://app.example.com";

    expect(allows(policy, site, `${site}${SHARED_FILE}`)).toBe(true);
  });

  it.each([
    { site: "http://[::1]:3000", api: "/_agpt/api", uploads: "/_agpt/api" },
    { site: "https://[2001:db8::1]", api: "/_agpt/api", uploads: "/_agpt/api" },
    { site: "http://my_box:3000", api: "/_agpt/api", uploads: "/_agpt/api" },
    {
      site: "http://[::1]:3000",
      api: "http://[::1]:8006/api",
      uploads: "http://[::1]:8006/api",
    },
  ])(
    "still shows its own pictures at an address a policy can't name: $site, $api",
    ({ site, api, uploads }) => {
      vi.stubEnv("BETTER_AUTH_URL", site);
      vi.stubEnv("NEXT_PUBLIC_AGPT_SERVER_URL", api);
      const policy = sharedPagePolicy(new URL(site).host);

      for (const path of [
        SHARED_FILE,
        `${uploads}${ON_DISK}`,
        "/autogpt-logo-light-bg.png",
      ]) {
        const url = new URL(path, site).href;
        expect(allows(policy, site, url), url).toBe(true);
      }
      // An API at such an address of its own has only its scheme to be named by,
      // which lets in every other site's too.
      const isAPIElsewhere = api.startsWith("http:");
      expect(allows(policy, site, "https://pictures.example/a.png")).toBe(
        isAPIElsewhere,
      );
    },
  );

  it.each(["a.example; script-src *", "a.example b.example", "*", "", null])(
    "never writes a host that isn't one: %s",
    (host) => {
      const directives = sharedPagePolicy(host).split("; ");

      expect(directives).toHaveLength(6);
      expect(directives[1]).toContain(" 'self' ");
      expect(directives.join(" ")).not.toMatch(/ \*|a\.example|b\.example/);
    },
  );

  // Checked in Chromium with Mermaid 11.17.2: with each of these limited, no
  // diagram asked another site for anything, and without `media-src` a video did.
  it("limits all that a diagram can load, however it writes the address", () => {
    const site = "https://app.example.com";
    const policy = sharedPagePolicy("app.example.com");

    for (const kind of ["img-src", "media-src", "style-src", "font-src"]) {
      const outside = "https://pictures.example/a";
      expect(allows(policy, site, outside, kind), kind).toBe(false);
      expect(sourcesOf(policy, kind).length, kind).toBeGreaterThan(0);
      expect(sourcesOf(policy, kind), kind).not.toContain("https:");
      expect(sourcesOf(policy, kind), kind).not.toContain("*");
    }
    expect(sourcesOf(policy, "object-src")).toEqual(["'none'"]);
    // What the page itself needs of them.
    expect(allows(policy, site, `${site}${SHARED_FILE}`, "media-src")).toBe(
      true,
    );
    const script = `${site}/_next/static/css/a.css`;
    expect(allows(policy, site, script, "style-src")).toBe(true);
    expect(sourcesOf(policy, "style-src")).toContain("'unsafe-inline'");
    const font = `${site}/_next/static/media/a.woff2`;
    expect(allows(policy, site, font, "font-src")).toBe(true);
  });
});

function sourcesOf(policy: string, kind: string): string[] {
  const rule = policy.split("; ").find((each) => each.startsWith(`${kind} `));
  return rule?.split(" ").slice(1) ?? [];
}

// As a browser matches an address with an image source: the scheme (the page's
// own when the source has none), the host, and the path, a prefix when it ends
// in a slash.
function allows(
  policy: string,
  site: string,
  url: string,
  kind = "img-src",
): boolean {
  return sourcesOf(policy, kind).some((source) => {
    if (source === "'unsafe-inline'") return false;
    // A page asked for over https is let in where http is.
    if (source === "http:") return /^https?:/.test(url);
    if (source.endsWith(":")) return url.startsWith(source);
    if (source === "'self'") return new URL(url).origin === site;
    const full = source.includes("://")
      ? source
      : `${new URL(site).protocol}//${source}`;
    const [allowed, asked] = [new URL(full), new URL(url)];
    // No browser reads a source with such a host.
    if (/[[_]/.test(allowed.hostname)) return false;
    return (
      allowed.origin === asked.origin &&
      (allowed.pathname.endsWith("/")
        ? asked.pathname.startsWith(allowed.pathname)
        : asked.pathname === allowed.pathname)
    );
  });
}
