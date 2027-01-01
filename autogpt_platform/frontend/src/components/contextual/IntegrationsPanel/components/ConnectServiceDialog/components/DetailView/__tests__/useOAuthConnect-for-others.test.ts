import { act, renderHook } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";

import { getV1InitiateOauthFlow } from "@/app/api/__generated__/endpoints/integrations/integrations";

import { useOAuthConnect } from "../useOAuthConnect";

vi.mock("@tanstack/react-query", () => ({
  useQueryClient: () => ({ invalidateQueries: vi.fn() }),
}));

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
  openOAuthPopup: vi.fn(() => ({
    promise: new Promise(() => {}),
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  })),
}));

vi.mock("@/app/api/__generated__/endpoints/integrations/integrations", () => ({
  getV1InitiateOauthFlow: vi.fn(),
  postV1ExchangeOauthCodeForTokens: vi.fn(),
  getGetV1ListCredentialsQueryKey: vi.fn(() => ["credentials"]),
}));

const known = vi.hoisted(() => ({
  scopes: undefined as string[] | undefined,
}));
vi.mock("../../../owner/ConnectOwner", () => ({
  useConnectingFor: () => ({
    isForOthers: true,
    scopesToAsk: () => Promise.resolve(known.scopes),
    hold: () => () => {},
    readyToMake: () => Promise.resolve(),
  }),
}));

const initiate = vi.mocked(getV1InitiateOauthFlow);

beforeEach(() => {
  initiate.mockReset();
  initiate.mockResolvedValue({
    status: 200,
    data: { login_url: "https://service.test", state_token: "a-state" },
  } as never);
});

it.each([
  ["what the work there needs", ["read", "write"], "read,write"],
  ["what its caller needs, when nothing is known", undefined, "read"],
])("asks for %s in a sign-in for others", async (_, scopes, asked) => {
  known.scopes = scopes;
  const { result } = renderHook(() =>
    useOAuthConnect({
      provider: "github",
      scopes: ["read"],
      onSuccess: vi.fn(),
    }),
  );
  await act(async () => {
    void result.current.connect();
  });
  expect(initiate).toHaveBeenCalledExactlyOnceWith(
    "github",
    { scopes: asked },
    expect.anything(),
  );
});
