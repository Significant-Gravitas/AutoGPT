// @vitest-environment node
import type { APIResponse } from "@playwright/test";
import { expect, test, vi } from "vitest";
import { requestPrefetch } from "../rsc-prefetch";

const requested = new URL("https://app.example/admin/settings");
const headers = { RSC: "1", "Next-Router-Prefetch": "1" };

function response(status: number, location?: string) {
  return {
    status: () => status,
    headers: () => (location ? { location } : {}),
  } as APIResponse;
}

test("the prefetch checks the response after a canonical RSC redirect", async () => {
  const denied = response(403);
  const get = vi
    .fn()
    .mockResolvedValueOnce(response(307, "/admin/settings?_rsc=cache-key"))
    .mockResolvedValueOnce(denied);
  expect(await requestPrefetch({ get }, requested, headers)).toBe(denied);
  expect(get.mock.calls).toEqual([
    [requested.href, { headers, maxRedirects: 0 }],
    [`${requested.href}?_rsc=cache-key`, { headers, maxRedirects: 0 }],
  ]);
});

test.each([
  [307, "/"],
  [307, "/login?_rsc=cache-key"],
  [307, "https://other.example/admin/settings?_rsc=cache-key"],
  [307, "/admin/settings?_rsc=cache-key&login=1"],
  [307, "/admin/settings?_rsc="],
  [302, "/admin/settings?_rsc=cache-key"],
])(
  "does not follow an unrelated redirect (%s, %s)",
  async (status, location) => {
    const redirect = response(status, location);
    const get = vi.fn().mockResolvedValueOnce(redirect);
    expect(await requestPrefetch({ get }, requested, headers)).toBe(redirect);
    expect(get).toHaveBeenCalledTimes(1);
  },
);

test("a repeated canonical redirect is returned to the failure check", async () => {
  const redirect = response(307, "/admin/settings?_rsc=cache-key");
  const get = vi.fn().mockResolvedValue(redirect);
  expect(await requestPrefetch({ get }, requested, headers)).toBe(redirect);
  expect(get).toHaveBeenCalledTimes(2);
});
