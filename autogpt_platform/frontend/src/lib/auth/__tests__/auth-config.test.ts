import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("pg", () => ({ Pool: vi.fn() }));
vi.mock("better-auth", () => ({
  betterAuth: vi.fn((options: unknown) => ({ options })),
}));
vi.mock("better-auth/next-js", () => ({
  nextCookies: vi.fn(() => ({ id: "next-cookies" })),
}));
vi.mock("better-auth/plugins", () => ({
  admin: vi.fn(() => ({ id: "admin" })),
  bearer: vi.fn(() => ({ id: "bearer", hooks: { before: [], after: [] } })),
  jwt: vi.fn((opts: unknown) => ({ id: "jwt", opts })),
}));
vi.mock("../supabase-bridge", () => ({
  supabaseBridge: vi.fn(() => ({ id: "supabase-bridge" })),
}));
const sendAuthEmailMock = vi.fn();
vi.mock("../email", () => ({
  sendAuthEmail: (...args: unknown[]) => sendAuthEmailMock(...args),
}));
const provisionPlatformUserMock = vi.fn();
vi.mock("../provision-platform-user", () => ({
  provisionPlatformUser: (...args: unknown[]) =>
    provisionPlatformUserMock(...args),
}));

interface JwtPluginOptions {
  jwt: {
    audience: string;
    expirationTime: string;
    definePayload: (args: {
      user: { id: string; email: string; name: string; role?: string };
      session: { id: string };
    }) => {
      email: string;
      role: string;
      user_metadata: { name: string };
      sid: string;
    };
  };
}

interface AuthEmailArgs {
  user: { email: string };
  url: string;
}

interface CapturedAuthOptions {
  databaseHooks: {
    user: {
      create: {
        after: (user: {
          id: string;
          email: string;
          name: string;
          emailVerified?: boolean;
        }) => Promise<void>;
      };
    };
  };
  emailAndPassword: {
    minPasswordLength: number;
    revokeSessionsOnPasswordReset: boolean;
    password: {
      hash: (password: string) => Promise<string>;
      verify: (args: { hash: string; password: string }) => Promise<boolean>;
    };
    sendResetPassword: (args: AuthEmailArgs) => Promise<void>;
  };
  emailVerification: {
    sendVerificationEmail: (args: AuthEmailArgs) => Promise<void>;
  };
  user: {
    changeEmail: {
      enabled: boolean;
      updateEmailWithoutVerification: boolean;
      sendChangeEmailConfirmation: (args: {
        user: { email: string };
        newEmail: string;
        url: string;
        token: string;
      }) => Promise<void>;
    };
  };
  advanced: { database: { generateId: () => string } };
  database: { type: string; transaction?: boolean };
  socialProviders: Record<string, { clientId: string; clientSecret: string }>;
  plugins: Array<{ id: string; opts?: JwtPluginOptions }>;
}

async function loadAuthOptions(): Promise<CapturedAuthOptions> {
  // The global vitest setup mocks @/lib/auth/auth to keep the pg pool out of
  // page tests; undo that here so we exercise the real config module.
  vi.doUnmock("../auth");
  vi.resetModules();
  const mod = (await import("../auth")) as unknown as {
    auth: { options: CapturedAuthOptions };
  };
  return mod.auth.options;
}

const PROVIDER_ENV_KEYS = [
  "AUTH_APPLE_APP_BUNDLE_IDENTIFIER",
  "AUTH_APPLE_CLIENT_ID",
  "AUTH_APPLE_TEAM_ID",
  "AUTH_APPLE_KEY_ID",
  "AUTH_APPLE_PRIVATE_KEY",
  "AUTH_GOOGLE_CLIENT_ID",
  "AUTH_GOOGLE_CLIENT_SECRET",
  "AUTH_GITHUB_CLIENT_ID",
  "AUTH_GITHUB_CLIENT_SECRET",
  "AUTH_DISCORD_CLIENT_ID",
  "AUTH_DISCORD_CLIENT_SECRET",
  "AUTH_MICROSOFT_CLIENT_ID",
  "AUTH_MICROSOFT_CLIENT_SECRET",
];

beforeEach(() => {
  sendAuthEmailMock.mockReset();
  provisionPlatformUserMock.mockReset();
  for (const key of PROVIDER_ENV_KEYS) {
    vi.stubEnv(key, "");
  }
});

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("auth config", () => {
  it("revokes all sessions on password reset and enforces the 12-char password floor on the raw endpoints", async () => {
    const options = await loadAuthOptions();

    expect(options.emailAndPassword.revokeSessionsOnPasswordReset).toBe(true);
    // Must be 12, not GoTrue's old 6: the Better Auth handler mounts
    // /sign-up/email and /reset-password directly, so this is the real floor
    // for every set-password path (the signup zod only guards the form).
    expect(options.emailAndPassword.minPasswordLength).toBe(12);
  });

  it("hashes passwords with bcrypt and verifies them round-trip", async () => {
    const options = await loadAuthOptions();
    const { hash, verify } = options.emailAndPassword.password;

    const hashed = await hash("correct horse battery staple");

    expect(hashed).toMatch(/^\$2[aby]\$10\$/);
    expect(
      await verify({ hash: hashed, password: "correct horse battery staple" }),
    ).toBe(true);
    expect(await verify({ hash: hashed, password: "wrong password" })).toBe(
      false,
    );
  });

  it("configures the JWT plugin with the Supabase-compatible audience and expiry", async () => {
    const options = await loadAuthOptions();
    const jwtPlugin = options.plugins.find((plugin) => plugin.id === "jwt");

    expect(jwtPlugin?.opts?.jwt.audience).toBe("authenticated");
    expect(jwtPlugin?.opts?.jwt.expirationTime).toBe("1h");
  });

  it("signs user tokens with the rotating RSA-3072 key that service tokens use", async () => {
    const options = await loadAuthOptions();
    const jwtPlugin = options.plugins.find((plugin) => plugin.id === "jwt");
    const { SIGNING_KEY_OPTIONS } = await import("../signing-keys");

    expect(SIGNING_KEY_OPTIONS.jwks.keyPairConfig).toEqual({
      alg: "RS256",
      modulusLength: 3072,
    });
    expect(jwtPlugin?.opts).toMatchObject(SIGNING_KEY_OPTIONS);
  });

  it("maps admin users to the admin role and everyone else to authenticated in the JWT payload", async () => {
    const options = await loadAuthOptions();
    const jwtPlugin = options.plugins.find((plugin) => plugin.id === "jwt");
    const definePayload = jwtPlugin?.opts?.jwt.definePayload;

    expect(definePayload).toBeDefined();
    expect(
      definePayload?.({
        session: { id: "session-1" },
        user: {
          id: "u1",
          email: "admin@example.com",
          name: "Admin",
          role: "admin",
        },
      }),
    ).toEqual({
      sid: "session-1",
      email: "admin@example.com",
      role: "admin",
      user_metadata: { name: "Admin" },
    });
    expect(
      definePayload?.({
        session: { id: "session-2" },
        user: {
          id: "u2",
          email: "user@example.com",
          name: "Regular",
          role: "user",
        },
      }),
    ).toEqual({
      sid: "session-2",
      email: "user@example.com",
      role: "authenticated",
      user_metadata: { name: "Regular" },
    });
  });

  it("runs the database without transactions", async () => {
    // Better Auth would hold a pool connection for a whole sign-up while the
    // session hook waits on the same pool for another (see auth.ts).
    const options = await loadAuthOptions();

    expect(options.database).toMatchObject({
      type: "postgres",
      transaction: false,
    });
  });

  it("generates UUID-shaped database ids", async () => {
    const options = await loadAuthOptions();

    const id = options.advanced.database.generateId();

    expect(id).toMatch(
      /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i,
    );
  });

  it("registers no social providers when no provider env vars are set", async () => {
    const options = await loadAuthOptions();

    expect(options.socialProviders).toEqual({});
  });

  it("registers google when its client id and secret are configured", async () => {
    vi.stubEnv("AUTH_GOOGLE_CLIENT_ID", "google-client-id");
    vi.stubEnv("AUTH_GOOGLE_CLIENT_SECRET", "google-client-secret");

    const options = await loadAuthOptions();

    expect(options.socialProviders).toEqual({
      google: {
        clientId: "google-client-id",
        clientSecret: "google-client-secret",
        // Ready for a sign-in that connects (sign-in-connection.ts).
        accessType: "offline",
        getUserInfo: expect.any(Function),
      },
    });
  });

  it("registers microsoft for sign-in, letting the person pick an account", async () => {
    vi.stubEnv("AUTH_MICROSOFT_CLIENT_ID", "microsoft-client-id");
    vi.stubEnv("AUTH_MICROSOFT_CLIENT_SECRET", "microsoft-client-secret");

    const options = await loadAuthOptions();
    const microsoft = (
      options.socialProviders as Record<string, Record<string, unknown>>
    ).microsoft;

    expect(microsoft).toMatchObject({
      clientId: "microsoft-client-id",
      clientSecret: "microsoft-client-secret", // pragma: allowlist secret
      tenantId: "common",
      prompt: "select_account",
      disableDefaultScope: true,
      scope: ["openid", "profile", "email"],
      // Only the redirect flow signs in until the app has a client of its
      // own (microsoft-native-sign-in.test.ts).
      disableIdTokenSignIn: true,
    });
  });

  it("sends password reset emails with the reset link, back to the reset page", async () => {
    const options = await loadAuthOptions();

    await options.emailAndPassword.sendResetPassword({
      user: { email: "user@example.com" },
      url: "https://platform.example.com/reset/abc?callbackURL=%2Flibrary",
    });

    expect(sendAuthEmailMock).toHaveBeenCalledWith({
      to: "user@example.com",
      type: "reset_password",
      url: `https://platform.example.com/reset/abc?callbackURL=${encodeURIComponent("http://localhost:3000/reset-password")}`,
    });
  });

  it("sends verification emails with the verification link", async () => {
    const options = await loadAuthOptions();

    await options.emailVerification.sendVerificationEmail({
      user: { email: "new@example.com" },
      url: "https://platform.example.com/verify?token=xyz",
    });

    expect(sendAuthEmailMock).toHaveBeenCalledWith({
      to: "new@example.com",
      type: "verify_email",
      url: "https://platform.example.com/verify?token=xyz",
    });
  });

  it("registers the supabase bridge and keeps nextCookies last in the plugin chain", async () => {
    const options = await loadAuthOptions();
    const pluginIds = options.plugins.map((plugin) => plugin.id);

    expect(pluginIds).toEqual([
      "admin",
      "bearer",
      "jwt",
      "supabase-bridge",
      "sign-in-code",
      "next-cookies",
    ]);
  });
});

describe("email verification", () => {
  it("is off unless AUTH_REQUIRE_EMAIL_VERIFICATION is exactly true", async () => {
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "");
    const off = (await loadAuthOptions()) as unknown as {
      emailAndPassword: { requireEmailVerification: boolean };
    };
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "true");
    const on = (await loadAuthOptions()) as unknown as {
      emailAndPassword: { requireEmailVerification: boolean };
    };

    expect(off.emailAndPassword.requireEmailVerification).toBe(false);
    expect(on.emailAndPassword.requireEmailVerification).toBe(true);
  });

  it("re-sends the link to an unverified sign-in and signs the user in from it", async () => {
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "true");
    const options = (await loadAuthOptions()) as unknown as {
      emailVerification: Record<string, unknown>;
    };

    // Without sendOnSignIn, accounts created before the flag was flipped
    // would hit a 403 with no way to get a link.
    expect(options.emailVerification.sendOnSignIn).toBe(true);
    // Applied by the confirm page's click, never by the link's own GET
    // (verify-email-confirm-flow.test.ts).
    expect(options.emailVerification.autoSignInAfterVerification).toBe(true);
    expect(options.emailVerification.expiresIn).toBe(60 * 60 * 24);
    // Sign-up sends the link only when verification is required (Better
    // Auth's default), so leaving the flag off changes nothing.
    expect(options.emailVerification.sendOnSignUp).toBeUndefined();
  });

  it("does not sign in from a verify link with the flag off", async () => {
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "false");
    const options = (await loadAuthOptions()) as unknown as {
      emailVerification: Record<string, unknown>;
    };

    expect(options.emailVerification.autoSignInAfterVerification).toBe(false);
  });
});

describe("team email sign-up", () => {
  type CreateUserHook = (
    user: { email: string; emailVerified?: boolean },
    ctx: { path?: string } | null,
  ) => Promise<void>;

  async function loadCreateUserHook() {
    const options = (await loadAuthOptions()) as unknown as {
      databaseHooks: { user: { create: { before: CreateUserHook } } };
    };
    return options.databaseHooks.user.create.before;
  }

  it("refuses a password sign-up as an @agpt.co address", async () => {
    const createUser = await loadCreateUserHook();

    await expect(
      createUser({ email: "made-up@agpt.co" }, { path: "/sign-up/email" }),
    ).rejects.toMatchObject({
      statusCode: 403,
      body: { code: "TEAM_EMAIL_REQUIRES_GOOGLE" },
    });
  });

  it("lets Google create an @agpt.co account", async () => {
    const createUser = await loadCreateUserHook();

    await expect(
      createUser(
        { email: "someone@agpt.co", emailVerified: true },
        { path: "/callback/google" },
      ),
    ).resolves.toBeUndefined();
  });

  it("leaves other password sign-ups to the signup gate", async () => {
    const createUser = await loadCreateUserHook();

    await expect(
      createUser({ email: "qa@previews.agpt.co" }, { path: "/sign-up/email" }),
    ).resolves.toBeUndefined();
    await expect(
      createUser({ email: "new@example.com" }, { path: "/sign-up/email" }),
    ).resolves.toBeUndefined();
  });

  it("refuses an @agpt.co address written on /change-email, not from the confirmation link", async () => {
    const options = (await loadAuthOptions()) as unknown as {
      databaseHooks: {
        user: {
          update: {
            before: (
              user: { email?: string; name?: string },
              ctx: { path?: string } | null,
            ) => Promise<void>;
          };
        };
      };
    };
    const updateUser = options.databaseHooks.user.update.before;

    await expect(
      updateUser({ email: "made-up@agpt.co" }, { path: "/change-email" }),
    ).rejects.toMatchObject({
      statusCode: 403,
      body: { code: "TEAM_EMAIL_REQUIRES_GOOGLE" },
    });
    await expect(
      updateUser({ email: "someone@agpt.co" }, { path: "/verify-email" }),
    ).resolves.toBeUndefined();
    await expect(
      updateUser({ email: "new@example.com" }, { path: "/change-email" }),
    ).resolves.toBeUndefined();
    await expect(
      updateUser({ name: "Someone" }, { path: "/update-user" }),
    ).resolves.toBeUndefined();
  });
});

describe("change email", () => {
  it("enables email change and routes the approval mail to the current address", async () => {
    const options = await loadAuthOptions();

    expect(options.user.changeEmail.enabled).toBe(true);

    await options.user.changeEmail.sendChangeEmailConfirmation({
      user: { email: "old@example.com" },
      newEmail: "new@example.com",
      url: "https://app/approve?token=t",
      token: "t",
    });

    expect(sendAuthEmailMock).toHaveBeenCalledWith({
      to: "old@example.com",
      type: "change_email",
      url: "https://app/approve?token=t",
      newEmail: "new@example.com",
    });
  });

  it("uses only change-email option names Better Auth actually supports", async () => {
    // Regression guard: the config previously used `sendChangeEmailVerification`,
    // which does not exist in Better Auth. Unknown keys are silently ignored, so
    // the approval mail quietly fell through to the default handler and went to
    // the NEW address instead of the current one — losing the anti-takeover
    // protection. Assert the supported names, and that the dead one is gone.
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "false");
    const options = await loadAuthOptions();
    const changeEmail = options.user.changeEmail as unknown as Record<
      string,
      unknown
    >;

    expect(typeof changeEmail.sendChangeEmailConfirmation).toBe("function");
    expect(changeEmail.sendChangeEmailVerification).toBeUndefined();
    // With email verification off, an unverified user's change applies at once.
    expect(changeEmail.updateEmailWithoutVerification).toBe(true);
  });
});

describe("auth table names", () => {
  it("overrides every Better Auth default table name", async () => {
    // The defaults (user, session, ...) case-collide with the platform's
    // PascalCase tables (`user` vs `User`) and read ambiguously next to them.
    // These must stay in lockstep with schema.prisma's @@map values and the
    // backend migrations — a mismatch strands Better Auth on missing tables.
    const options = (await loadAuthOptions()) as unknown as {
      user: { modelName?: string };
      session: { modelName?: string };
      account: { modelName?: string };
      verification: { modelName?: string };
      plugins: Array<{
        id: string;
        opts?: { schema?: { jwks?: { modelName?: string } } };
      }>;
    };

    expect(options.user.modelName).toBe("UserAuthIdentity");
    expect(options.session.modelName).toBe("UserAuthSession");
    expect(options.account.modelName).toBe("UserAuthAccount");
    expect(options.verification.modelName).toBe("UserAuthVerification");

    const jwtPlugin = options.plugins.find((plugin) => plugin.id === "jwt");
    expect(jwtPlugin?.opts?.schema?.jwks?.modelName).toBe("UserAuthJwks");
  });

  it("provisions the platform User row from the user.create.after hook", async () => {
    const options = await loadAuthOptions();
    const user = { id: "user-1", email: "new@example.com", name: "new" };

    await options.databaseHooks.user.create.after(user);

    expect(provisionPlatformUserMock).toHaveBeenCalledTimes(1);
    const [pool, provisionedUser] = provisionPlatformUserMock.mock.calls[0];
    // Reuses the shared auth pool rather than opening a second connection.
    expect(pool).toBeDefined();
    expect(provisionedUser).toEqual(user);
  });

  it("defers an unverified password sign-up's User row to the verification link when verification is required", async () => {
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "true");
    const options = await loadAuthOptions();

    await options.databaseHooks.user.create.after({
      id: "user-1",
      email: "new@example.com",
      name: "new",
      emailVerified: false,
    });

    expect(provisionPlatformUserMock).not.toHaveBeenCalled();
  });

  it("still provisions a Google identity at creation when verification is required", async () => {
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "true");
    const options = await loadAuthOptions();
    const user = {
      id: "user-1",
      email: "new@gmail.com",
      name: "new",
      emailVerified: true,
    };

    await options.databaseHooks.user.create.after(user);

    expect(provisionPlatformUserMock).toHaveBeenCalledTimes(1);
    expect(provisionPlatformUserMock.mock.calls[0][1]).toEqual(user);
  });

  it("provisions an unverified password sign-up at creation when verification is off", async () => {
    vi.stubEnv("AUTH_REQUIRE_EMAIL_VERIFICATION", "false");
    const options = await loadAuthOptions();

    await options.databaseHooks.user.create.after({
      id: "user-1",
      email: "new@example.com",
      name: "new",
      emailVerified: false,
    });

    expect(provisionPlatformUserMock).toHaveBeenCalledTimes(1);
  });
});
