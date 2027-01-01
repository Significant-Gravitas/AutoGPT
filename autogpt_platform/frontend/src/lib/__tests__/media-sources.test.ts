import { afterEach, describe, expect, it, vi } from "vitest";
import { CHAT_IMAGE_TOKEN_PREFIXES } from "@/app/(platform)/copilot/helpers/chatImageTokens";
import { treatMedia } from "../media-sources";

const FILE = "0f8fad5b-d9cb-469f-a165-70867728950e";
const HERE = window.location.origin;

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("treatMedia", () => {
  it.each([
    `/api/proxy/api/workspace/files/${FILE}/download`,
    `/api/workspace/files/${FILE}/download?organizationId=org`,
    `/api/proxy/api/workspace/files/${FILE}/preview?size=2`,
    `/api/proxy/api/public/shared/token/files/${FILE}/download`,
    `/api/proxy/api/public/shared/chats/token/files/${FILE}/download`,
    `${HERE}/api/proxy/api/workspace/files/${FILE}/download`,
    "/api/store/media/user/images/a.png",
    ...Object.values(CHAT_IMAGE_TOKEN_PREFIXES).map((prefix) => `${prefix}a`),
    "data:image/png;base64,AAAA",
    "blob:https://example.com/a",
  ])("draws a file kept here anywhere: %s", (url) => {
    expect(treatMedia(url, { allowOutside: true })).toBe("draw");
    expect(treatMedia(url, { allowOutside: false })).toBe("draw");
  });

  it.each([
    "/anything.png",
    "/chat-token/anything/a",
    "/api/proxy/api/library/agents",
    `/api/proxy/api/workspace/files/${FILE}`,
    `/api/proxy/api/workspace/files/../../../../a?x=/api/workspace/files/${FILE}/download`,
    `/api/proxy/api/workspace/files/%2e%2e/download`,
    `${HERE}/anything.png`,
    `//${window.location.host}/anything.png`,
    "https://api.example.com/anything.png",
    "https://www.app.example.com/anything.png",
    "https://name:word@pictures.example/a.png",
    "ftp://pictures.example/a.png",
    "http://",
  ])("names anything else on this site, or unreadable: %s", (url) => {
    vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "https://app.example.com");
    vi.stubEnv("NEXT_PUBLIC_AGPT_SERVER_URL", "https://api.example.com/api");
    expect(treatMedia(url, { allowOutside: true })).toBe("name");
    expect(treatMedia(url, { allowOutside: false })).toBe("name");
  });

  it("tells the app, its API and another port of one machine apart", () => {
    vi.stubEnv("NEXT_PUBLIC_FRONTEND_BASE_URL", "http://home.example:3000");
    vi.stubEnv("NEXT_PUBLIC_AGPT_SERVER_URL", "http://home.example:8006/api");
    const known = { allowOutside: false };
    const api = "http://home.example:8006/api";

    for (const file of [
      `http://home.example:3000/api/proxy/api/workspace/files/${FILE}/download`,
      `${api}/workspace/files/${FILE}/download`,
      `${api}/store/media/user/images/a.png`,
    ]) {
      expect(treatMedia(file, known), file).toBe("draw");
    }
    expect(treatMedia("http://home.example:3000/a.png", known)).toBe("name");
    expect(treatMedia(`${api}/anything`, known)).toBe("name");
    expect(treatMedia("http://home.example:9000/a.png", known)).toBe("link");
  });

  it("draws another site's https address only where it may", () => {
    const url = "https://pictures.example/a.png?w=2";
    expect(treatMedia(url, { allowOutside: true })).toBe("draw");
    expect(treatMedia(url, { allowOutside: false })).toBe("link");
    const plain = "http://pictures.example/a.png";
    expect(treatMedia(plain, { allowOutside: true })).toBe("link");
  });
});
