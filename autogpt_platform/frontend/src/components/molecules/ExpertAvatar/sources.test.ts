import { afterEach, expect, it, vi } from "vitest";
import { resolveExpertAvatarUrl } from "./helpers";

const UPLOADED = "/api/store/submissions/media/user-1/images/a1b2.png";
const ON_DISK = "/api/store/media/user-1/images/a1b2.png";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

// The backend saves the same list: `experts/models_test.py`.
it.each([
  {
    setup: "hosted",
    frontend: "https://app.example.com",
    api: "https://api.example.com/api",
    drawn: [
      UPLOADED,
      `/api/proxy${UPLOADED}`,
      `https://app.example.com${UPLOADED}`,
      `https://api.example.com${UPLOADED}`,
    ],
    refused: [
      `/_agpt${UPLOADED}`,
      `https://api.example.com/api/proxy${UPLOADED}`,
    ],
  },
  {
    setup: "compose",
    frontend: "http://localhost:3000",
    api: "http://localhost:8006/api",
    drawn: [`http://localhost:8006${ON_DISK}`, ON_DISK, `/api/proxy${ON_DISK}`],
    refused: [`http://localhost:8007${ON_DISK}`, "http://localhost:8006/a.png"],
  },
  {
    setup: "single container",
    frontend: "https://home.example.com",
    api: "/_agpt/api",
    drawn: [`https://home.example.com/_agpt${ON_DISK}`, `/_agpt${ON_DISK}`],
    refused: [
      `/other${ON_DISK}`,
      `/_agpt/api/store/skills/a/files${ON_DISK}`,
      "/_agpt/experts/maria.svg",
    ],
  },
  {
    setup: "API in a folder",
    frontend: "https://app.example.com",
    api: "https://api.example.com/platform/api",
    drawn: [`https://api.example.com/platform${ON_DISK}`, ON_DISK],
    refused: [
      `https://api.example.com${ON_DISK}`,
      `/platform${ON_DISK}`,
      "https://api.example.com/platform/experts/maria.svg",
    ],
  },
])(
  "draws an upload at the address each setup gives it: $setup",
  ({ frontend, api, drawn, refused }) => {
    vi.stubGlobal("window", { location: { origin: frontend } });
    vi.stubEnv("NEXT_PUBLIC_AGPT_SERVER_URL", api);

    expect(drawn.map((url) => resolveExpertAvatarUrl(url))).toEqual(drawn);
    for (const url of refused) {
      expect(resolveExpertAvatarUrl(url)).not.toBe(url);
    }
  },
);

it("draws a picture on another site whose name IDNA doesn't allow", () => {
  for (const url of [
    "https://image_cdn.example/a.png",
    "https://b\u00fccher_1.example/a.png",
    "https://[2001:db8::1]/a.png",
  ]) {
    expect(resolveExpertAvatarUrl(url)).toBe(url);
  }
});
