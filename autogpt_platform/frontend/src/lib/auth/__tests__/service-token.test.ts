import { beforeEach, describe, expect, it, vi } from "vitest";

const signJWTMock = vi.fn();
vi.mock("better-auth/plugins/jwt", async (importOriginal) => ({
  ...(await importOriginal<typeof import("better-auth/plugins/jwt")>()),
  signJWT: (...args: unknown[]) => signJWTMock(...args),
}));

const fakeAuthContext = { adapter: {}, secretConfig: "better-auth-secret" };
vi.mock("../auth", () => ({
  auth: { $context: Promise.resolve(fakeAuthContext) },
}));

import {
  FRONTEND_SERVICE_SUBJECT,
  mintServiceToken,
  SERVICE_TOKEN_AUDIENCE,
} from "../service-token";
import { SIGNING_KEY_OPTIONS } from "../signing-keys";

interface CapturedSignArgs {
  options: unknown;
  payload: {
    sub: string;
    aud: string;
    scope: string;
    iat: number;
    exp: number;
  };
}

beforeEach(() => {
  signJWTMock.mockReset();
  signJWTMock.mockResolvedValue("signed-service-token");
});

describe("mintServiceToken", () => {
  it("signs with the Better Auth context and returns the token", async () => {
    const token = await mintServiceToken("auth-email:send");

    expect(token).toBe("signed-service-token");
    expect(signJWTMock).toHaveBeenCalledTimes(1);
    const [ctx] = signJWTMock.mock.calls[0] as [{ context: unknown }];
    expect(ctx.context).toBe(fakeAuthContext);
  });

  it("mints a 60-second token with the service subject, audience, and scope", async () => {
    await mintServiceToken("auth-email:send");

    const [, config] = signJWTMock.mock.calls[0] as [unknown, CapturedSignArgs];
    expect(config.payload.sub).toBe(FRONTEND_SERVICE_SUBJECT);
    expect(config.payload.aud).toBe(SERVICE_TOKEN_AUDIENCE);
    expect(config.payload.scope).toBe("auth-email:send");
    expect(config.payload.exp - config.payload.iat).toBe(60);
  });

  it("signs with the jwt plugin's own key options, so it uses the user tokens' key", async () => {
    await mintServiceToken("auth-email:send");

    const [, config] = signJWTMock.mock.calls[0] as [unknown, CapturedSignArgs];
    expect(config.options).toBe(SIGNING_KEY_OPTIONS);
  });

  it("adds vouched claims without letting them override the token's identity", async () => {
    await mintServiceToken("client-country", {
      country: "DE",
      sub: "user-1",
      aud: "authenticated",
      scope: "admin",
    });

    const [, config] = signJWTMock.mock.calls[0] as [
      unknown,
      CapturedSignArgs & { payload: { country: string } },
    ];
    expect(config.payload.country).toBe("DE");
    expect(config.payload.sub).toBe(FRONTEND_SERVICE_SUBJECT);
    expect(config.payload.aud).toBe(SERVICE_TOKEN_AUDIENCE);
    expect(config.payload.scope).toBe("client-country");
  });
});
