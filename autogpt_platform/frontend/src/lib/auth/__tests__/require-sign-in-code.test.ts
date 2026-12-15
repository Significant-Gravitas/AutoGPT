// @vitest-environment node
import type { GenericEndpointContext } from "@better-auth/core";
import type { ValidateUserInfoSource } from "better-auth";
import { describe, expect, it } from "vitest";
import {
  PROFILE_EMAIL_MAX_LENGTH,
  PROFILE_IMAGE_URL_MAX_LENGTH,
  PROFILE_NAME_MAX_LENGTH,
} from "../profile-field-lengths";
import { requireSignInCode } from "../require-sign-in-code";

// What the hook decides before it reaches the database: a context it would
// have to use throws.
const untouchable = new Proxy({} as GenericEndpointContext, {
  get() {
    throw new Error("the hook should not need the request for this");
  },
});

// A browser's request, which the hook reads to tell the app apart; anything
// of the context beyond that still throws.
const fromBrowser = new Proxy(
  { headers: new Headers() },
  {
    get(target, key) {
      if (key === "headers" || key === "request") {
        return Reflect.get(target, key);
      }
      throw new Error("the hook should not need the request for this");
    },
  },
) as unknown as GenericEndpointContext;

function linking(
  providerId: string,
  user: {
    email: string;
    emailVerified: boolean;
    name?: string;
    image?: string;
  },
  ctx: GenericEndpointContext = untouchable,
) {
  const source: ValidateUserInfoSource = {
    method: "oauth",
    action: "link-account",
    oauth: { providerId, profile: { email: user.email } },
  };
  return requireSignInCode({ user, source }, ctx);
}

describe("requireSignInCode", () => {
  it("leaves Apple to Better Auth's rule", async () => {
    expect(
      await linking("apple", {
        email: "pat@company.example",
        emailVerified: true,
      }),
    ).toBeUndefined();
  });

  it.each(["google", "microsoft", "github", "discord"])(
    "refuses %s's unverified address without emailing a code",
    async (provider) => {
      expect(
        await linking(provider, {
          email: "pat@company.example",
          emailVerified: false,
        }),
      ).toEqual({ error: "account_not_linked" });
    },
  );

  it("lets a Gmail address through Google join at once", async () => {
    expect(
      await linking("google", { email: "pat@gmail.com", emailVerified: true }),
    ).toBeUndefined();
  });

  it("refuses the app instead of emailing a code it has no page for", async () => {
    const source: ValidateUserInfoSource = {
      method: "oauth",
      action: "link-account",
      oauth: { providerId: "google", profile: {} },
    };
    const fromApp = new Proxy(
      { headers: new Headers({ "X-AutoGPT-Native": "1" }) },
      {
        get(target, key) {
          if (key === "headers" || key === "request") {
            return Reflect.get(target, key);
          }
          throw new Error("the hook should not need the request for this");
        },
      },
    ) as unknown as GenericEndpointContext;
    expect(
      await requireSignInCode(
        {
          user: { email: "pat@company.example", emailVerified: true },
          source,
        },
        fromApp,
      ),
    ).toEqual({ error: "account_not_linked" });
  });

  it.each([
    ["a name", { name: "a".repeat(PROFILE_NAME_MAX_LENGTH + 1) }],
    [
      "a picture URL",
      {
        image: `https://pictures.example/${"a".repeat(
          PROFILE_IMAGE_URL_MAX_LENGTH,
        )}`,
      },
    ],
    [
      "an address",
      { email: `${"a".repeat(PROFILE_EMAIL_MAX_LENGTH)}@company.example` },
    ],
  ])(
    "refuses %s the account cannot store, before a code goes out",
    async (_field, oversized) => {
      expect(
        await linking(
          "google",
          {
            email: "pat@company.example",
            emailVerified: true,
            ...oversized,
          },
          fromBrowser,
        ),
      ).toEqual({ error: "account_not_linked" });
    },
  );

  it("carries a name at the limit on to the checks that need the request", async () => {
    await expect(
      linking(
        "google",
        {
          email: "pat@company.example",
          emailVerified: true,
          name: "a".repeat(PROFILE_NAME_MAX_LENGTH),
        },
        fromBrowser,
      ),
    ).rejects.toThrow("the hook should not need the request");
  });

  it("asks nothing of a sign-up or a returning sign-in", async () => {
    for (const action of ["create-user", "sign-in"] as const) {
      const source: ValidateUserInfoSource = {
        method: "oauth",
        action,
        oauth: { providerId: "github", profile: {} },
      };
      expect(
        await requireSignInCode(
          {
            user: { email: "pat@company.example", emailVerified: false },
            source,
          },
          untouchable,
        ),
      ).toBeUndefined();
    }
  });
});
