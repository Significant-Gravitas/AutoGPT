import { betterAuth, type BetterAuthOptions } from "better-auth";
import {
  APIError,
  createAuthMiddleware,
  getIP,
  isAPIError,
} from "better-auth/api";
import { nextCookies } from "better-auth/next-js";
import { admin, jwt } from "better-auth/plugins";
import { nativeSessionBearer } from "./native-session-bearer";
import { appleOAuth } from "./apple-oauth";
import {
  assertAppleSignInRequest,
  appleTrustedOrigins,
  getAppleProvider,
  type AppleAccountUser,
} from "./apple-provider";
import { compare, hash } from "bcryptjs";
import { PostgresDialect } from "kysely";
import { assertSignInAllowed, assertSignUpAllowed } from "./access-blocks";
import { authDbPool } from "./auth-db-pool";
import { assertNotBannedAddress } from "./ban-record";
import {
  AUTH_COOKIE_PREFIX,
  getAuthBaseURL,
  usesSecureCookies,
} from "./base-url";
import { getTrustedClientIP, trustedProxies } from "./client-ip";
import { DISABLED_AUTH_PATHS } from "./disabled-paths";
import { IP_ADDRESS_HEADERS } from "./ip-address-headers";
import { assertNotDisposableEmail } from "./disposable-email";
import { runAfterResponse } from "./background-tasks";
import { mirrorVerifiedEmailToPlatformUser } from "./email-mirror";
import { sendAuthEmail } from "./email";
import {
  assertEmailDeliverable,
  assertEmailHasMailServer,
  sharedLookups,
} from "./email-deliverability";
import { limitAuthAttempts, refundSuccessfulAttempt } from "./attempt-limits";
import { isAwaitingEmailVerification } from "./email-verification";
import { emailRepeatSignUp } from "./existing-user-sign-up";
import { capAuthEmailsPerIP, IP_CAPPED_PATHS } from "./ip-email-cap";
import { recordAuthIP } from "./ip-log";
import {
  isLinkForAnotherAccount,
  OTHER_ACCOUNT_PATH,
  readVerificationLink,
} from "./link-account";
import { assertFollowedAsPage } from "./page-loads";
import {
  AUTH_PASSWORD_BCRYPT_COST,
  AUTH_PASSWORD_MIN_LENGTH,
} from "./password-policy";
import {
  platformUserExists,
  provisionPlatformUser,
} from "./provision-platform-user";
import {
  assertProfileFieldsFit,
  USER_ROW_MAX_LENGTHS,
} from "./profile-field-limits";
import { assertProviderVerifiedEmail } from "./provider-verified-email";
import {
  recordResetLinkAddress,
  type ResetLinkContext,
  verifyAddressTheResetLinkWasMailedTo,
} from "./reset-link-address";
import { revokeResetLinksMailedElsewhere } from "./reset-links";
import {
  RESET_LINK_EXPIRES_IN_SECONDS,
  withResetCallback,
} from "./set-password-link";
import { requireSignInCode } from "./require-sign-in-code";
import {
  alertNewSignInMethod,
  joinsAnAccount,
  noteSignUp,
} from "./sign-in-code-emails";
import { signInCode } from "./sign-in-code-plugin";
import { SIGNING_KEY_OPTIONS } from "./signing-keys";
import {
  holdsSignInsToAllowlist,
  isSignInAllowed,
  isSignupAllowed,
  readSignupGateConfig,
  SIGN_IN_NOT_ALLOWED_CODE,
  SIGN_IN_NOT_ALLOWED_MESSAGE,
  SIGN_UP_NOT_ALLOWED_CODE,
} from "./signup-gate";
import { supabaseBridge } from "./supabase-bridge";
import { getMicrosoftLoginProvider } from "./microsoft-login";
import { nativeMicrosoftIdToken } from "./microsoft-native-sign-in";
import {
  assertSignInScopes,
  withoutProviderTokens,
} from "./connect-at-sign-in";
import {
  connectSignIn,
  googleLoginProvider,
  microsoftLoginProvider,
} from "./sign-in-connection";
import { assertMicrosoftSignUpAllowed } from "./microsoft-sign-up-policy";
import {
  assertTeamEmailUsesGoogle,
  CHANGE_EMAIL_PATH,
  isTeamEmail,
} from "./team-email-policy";
import { sendVerificationLink } from "./verification-link";

const baseURL = getAuthBaseURL();

function getSocialProviders() {
  const providers: NonNullable<BetterAuthOptions["socialProviders"]> = {};

  for (const provider of ["google", "github", "discord"] as const) {
    const prefix = `AUTH_${provider.toUpperCase()}`;
    const clientId = process.env[`${prefix}_CLIENT_ID`];
    const clientSecret = process.env[`${prefix}_CLIENT_SECRET`];
    if (!clientId || !clientSecret) continue;
    if (provider === "google") {
      providers.google = googleLoginProvider(clientId, clientSecret);
    } else {
      providers[provider] = { clientId, clientSecret };
    }
  }

  const apple = getAppleProvider(findAppleAccountUser);
  if (apple) providers.apple = apple;

  const microsoft = getMicrosoftLoginProvider();
  if (!microsoft) return providers;
  return {
    ...providers,
    microsoft: {
      ...microsoftLoginProvider(microsoft),
      ...nativeMicrosoftIdToken(microsoft),
    },
  };
}

async function findAppleAccountUser(
  subject: string,
): Promise<AppleAccountUser | null> {
  const context = await auth.$context;
  const owner = await context.internalAdapter.findAccountOwnerByKey({
    providerId: "apple",
    accountId: subject,
  });
  return owner?.kind === "owned" ? owner.user : null;
}

const requireEmailVerification =
  process.env.AUTH_REQUIRE_EMAIL_VERIFICATION === "true";
// 24h, as GoTrue's confirmation links were; Better Auth's default is 1h.
const emailVerificationExpiresIn = 60 * 60 * 24;

const authSecret = process.env.BETTER_AUTH_SECRET;

function hasPlatformUser(userId: string) {
  return platformUserExists(authDbPool, userId);
}

// Better Auth hands database hooks the endpoint context, or null outside one.
type HookContext = {
  path?: string;
  params?: { id?: string };
  body?: unknown;
  headers?: Headers;
  request?: Request;
  context?: {
    options: BetterAuthOptions;
    internalAdapter?: {
      findUserById: (id: string) => Promise<{ email: string } | null>;
    };
  };
} | null;

// An admin creating an account (or acting as one) is not that account signing
// up or in from the admin's IP.
const ADMIN_CREATE_USER_PATH = "/admin/create-user";
const EMAIL_SIGN_UP_PATH = "/sign-up/email";

function getRequestIP(ctx: HookContext) {
  const headers = ctx?.headers ?? ctx?.request?.headers;
  if (!headers || !ctx?.context) return null;
  return getTrustedClientIP(getIP(headers, ctx.context.options));
}

export const auth = betterAuth({
  baseURL,
  secret: authSecret,
  trustedOrigins: appleTrustedOrigins,
  // Without database transactions, as before Better Auth 1.7, which turns
  // them on for a bare pg Pool. A sign-up would then hold one of the pool's
  // connections throughout while the session hook (access blocks, IP log)
  // waits on the same pool for another: at ten concurrent sign-ups every
  // connection waits forever.
  database: {
    dialect: new PostgresDialect({ pool: authDbPool }),
    type: "postgres",
    transaction: false,
  },
  telemetry: { enabled: false },
  disabledPaths: DISABLED_AUTH_PATHS,
  hooks: {
    before: createAuthMiddleware(async (ctx) => {
      assertFollowedAsPage(ctx.path, ctx.headers ?? ctx.request?.headers);
      // Before the endpoint reads the link, so it still works after a sign-out.
      if (ctx.path === "/verify-email") {
        const link = await readVerificationLink(
          ctx.query?.token,
          ctx.context.secret,
        );
        if (link && isLinkForAnotherAccount(link, await readSession(ctx))) {
          throw ctx.redirect(OTHER_ACCOUNT_PATH);
        }
      }
      // Before the lookups, so a sign-up is answered alike with or without an account.
      assertProfileFieldsFit(ctx.body);
      assertAppleSignInRequest(ctx.path, ctx.body);
      await assertSignInScopes(ctx.path, ctx.body);
      // Sign-in and reset emails are limited per IP and address (attempt-limits.ts).
      await limitAuthAttempts({
        path: ctx.path,
        body: ctx.body,
        headers: ctx.headers,
        context: ctx.context,
      });
      const signUpEmail =
        ctx.path === EMAIL_SIGN_UP_PATH && typeof ctx.body?.email === "string"
          ? ctx.body.email
          : null;
      // Before Better Auth looks the address up, so an address that already
      // has an account is refused the same way, in the same time.
      if (signUpEmail) {
        await assertEmailSignUpAllowed(signUpEmail, getRequestIP(ctx));
      }
      // With verification required, sign-up and resend email an address with
      // no session yet: at most a few per IP per window (ip-email-cap.ts).
      if (requireEmailVerification) {
        await capAuthEmailsPerIP({
          path: ctx.path,
          headers: ctx.headers,
          context: ctx.context,
        });
        // After the cap, so each mailer lookup spends one of the IP's slots,
        // and before the address is looked up, so it answers alike with or
        // without an account.
        if (
          IP_CAPPED_PATHS.has(ctx.path) &&
          typeof ctx.body?.email === "string"
        ) {
          await assertEmailDeliverable(ctx.body.email);
        }
      }
      // Here as well as in user.create.before: with verification required,
      // Better Auth answers a 403 from creating the user with its generic
      // "check your email" reply, which would hide the reason from the form.
      // Also before the lookup, so it answers alike with or without an account.
      if (signUpEmail) {
        assertSignUpPolicy(signUpEmail, ctx);
      }
      // A change of address too, as in user.update.before, but here before the
      // lookup, so a team address is answered alike with or without an account.
      if (
        ctx.path === CHANGE_EMAIL_PATH &&
        typeof ctx.body?.newEmail === "string"
      ) {
        await assertEmailChangePolicy(ctx, ctx.body.newEmail);
      }
    }),
    // A reset link only reaches whoever holds the address it was mailed to,
    // so opening one verifies that address, if it is still the account's: an
    // unverified account (a repeat sign-up's, or one from before the flag)
    // then logs in with the password just set. See reset-link-address.ts.
    // Better Auth has already saved the password and used up the token by
    // now, and a throw here would fail a reset that happened. So a failure is
    // logged and the address left unverified: the next sign-in sends a fresh
    // verify link (sendOnSignIn).
    after: createAuthMiddleware(async (ctx) => {
      // A successful sign-in doesn't count towards its address's limit.
      await refundSuccessfulAttempt({
        path: ctx.path,
        returned: ctx.context.returned,
        context: ctx.context,
      });
      if (ctx.path !== "/reset-password") return;
      if (isAPIError(ctx.context.returned)) return;
      const token = ctx.body?.token ?? ctx.query?.token;
      if (typeof token !== "string") return;
      try {
        await verifyAddressTheResetLinkWasMailedTo(
          await getAuthContext(),
          token,
        );
      } catch (error) {
        console.error("Failed to verify the address on password reset", {
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }),
  },
  databaseHooks: {
    user: {
      create: {
        // Fires for both email/password signup AND a first OAuth sign-in,
        // since both create a user row. The SQL data-migration bypasses it.
        before: async (
          user: { email: string; emailVerified?: boolean | null },
          ctx: HookContext,
        ) => {
          // First, so an unverified address is answered the same whether or
          // not an account uses it, before any later check tells them apart.
          assertProviderVerifiedEmail(user, ctx);
          // Also covers rows no request body carried: a provider's profile.
          assertProfileFieldsFit(user, USER_ROW_MAX_LENGTHS);
          // Microsoft's next: its refusals carry codes /login explains.
          assertMicrosoftSignUpAllowed(user, ctx);
          assertSignUpPolicy(user.email, ctx);
          // An email sign-up was already checked in hooks.before.
          if (
            ctx?.path === ADMIN_CREATE_USER_PATH ||
            ctx?.path === EMAIL_SIGN_UP_PATH
          ) {
            return;
          }
          await assertEmailSignUpAllowed(user.email, getRequestIP(ctx));
        },
        // Writes the platform `User` row (see provision-platform-user.ts). An
        // unverified identity gets it from /auth/callback?method=email instead.
        // Also logs the sign-up IP for /admin/users (ip-log.ts).
        after: async (
          user: {
            id: string;
            email: string;
            name: string;
            emailVerified?: boolean | null;
          },
          ctx: HookContext,
        ) => {
          // So the provider row a sign-up writes next sends no notice.
          noteSignUp(ctx, user.id);
          if (ctx?.path !== ADMIN_CREATE_USER_PATH) {
            await recordAuthIP(authDbPool, {
              userId: user.id,
              kind: "SIGN_UP",
              ipAddress: getRequestIP(ctx),
              userAgent: (ctx?.headers ?? ctx?.request?.headers)?.get(
                "user-agent",
              ),
            });
          }
          if (isAwaitingEmailVerification(user, requireEmailVerification)) {
            return;
          }
          await provisionPlatformUser(authDbPool, user);
        },
      },
      update: {
        // Every check shares this one hook; a `before` key cannot be declared twice.
        // An admin's update carries its fields nested, out of hooks.before's view.
        // An address an account moves to without proving it gets the same
        // team-address rule as a sign-up (team-email-policy.ts).
        before: async (
          user: Record<string, unknown> & { email?: string },
          ctx: HookContext,
        ) => {
          assertProfileFieldsFit(user, USER_ROW_MAX_LENGTHS);
          if (user.email) assertTeamEmailUsesGoogle(user.email, ctx);
        },
        // updateUserByEmail (fired when a change-email link is confirmed)
        // runs this hook post-commit; mirror the now-verified email onto the
        // platform User row so notifications/Stripe track the confirmed
        // identity. See email-mirror.ts for the why.
        // Also: reset links mailed to an address the account no longer has
        // stop working, whatever changed it (reset-links.ts).
        after: async (user: { id: string; email: string }) => {
          await getAuthContext()
            .then((context) => revokeResetLinksMailedElsewhere(context, user))
            .catch((error: unknown) => {
              console.error("Failed to revoke reset links after an update", {
                error: error instanceof Error ? error.message : String(error),
              });
            });
          await mirrorVerifiedEmailToPlatformUser(authDbPool, user);
        },
      },
    },
    // A sign-in provider that joins an account it didn't create emails the
    // account's owner (sign-in-code-emails.ts), alongside the response.
    account: {
      // Google's and Microsoft's tokens live only as the backend's encrypted
      // connection (connect-at-sign-in.ts).
      create: {
        before: async (account: { providerId?: string }) => ({
          data: withoutProviderTokens(account),
        }),
        after: async (
          account: { userId: string; providerId: string },
          ctx: HookContext,
        ) => {
          if (!joinsAnAccount(account, ctx)) return;
          runAfterResponse(
            getAuthContext().then((context) =>
              alertNewSignInMethod(context, account),
            ),
          );
        },
      },
      // A returning sign-in rewrites the tokens.
      update: {
        before: async (account: { providerId?: string }) => ({
          data: withoutProviderTokens(account),
        }),
      },
    },
    // Every sign-in method ends in a session, so this is where an IP block or
    // the allowlist refuses it and where its IP is logged. An impersonation
    // session is the admin's, with the admin's IP, so it is none of these.
    session: {
      create: {
        before: async (
          session: {
            userId: string;
            ipAddress?: string | null;
            impersonatedBy?: string | null;
          },
          ctx: HookContext,
        ) => {
          if (!ctx || session.impersonatedBy) return;
          await assertSignInAllowed(
            authDbPool,
            getTrustedClientIP(session.ipAddress),
          );
          await assertSignInPolicy(session.userId, ctx);
        },
        after: async (
          session: {
            userId: string;
            ipAddress?: string | null;
            userAgent?: string | null;
            impersonatedBy?: string | null;
          },
          ctx: HookContext,
        ) => {
          if (session.impersonatedBy) return;
          await recordAuthIP(authDbPool, {
            userId: session.userId,
            kind: "SIGN_IN",
            ipAddress: getTrustedClientIP(session.ipAddress),
            userAgent: session.userAgent,
          });
          // A Google or Microsoft sign-in that was granted the data scopes
          // becomes the account's connection (sign-in-connection.ts).
          await connectSignIn(ctx, session.userId);
        },
      },
    },
  },
  advanced: {
    // Better Auth's own choices, made explicit: the middleware looks the
    // session cookie and its cache up under the names these give them.
    cookiePrefix: AUTH_COOKIE_PREFIX,
    useSecureCookies: usesSecureCookies(baseURL),
    // Behind a proxy chain the client IP is only resolvable from the hops the
    // operator lists; without them every such caller shares one rate-limit bucket.
    ipAddress: {
      ipAddressHeaders: IP_ADDRESS_HEADERS,
      trustedProxies: trustedProxies(),
    },
    database: {
      // Keep UUID ids: platform User rows reuse the auth user id, and all
      // pre-migration ids are Supabase UUIDs.
      generateId: () => crypto.randomUUID(),
    },
    // Auth emails go out alongside the response instead of before it, so a
    // sign-up takes as long whether or not the address already has an
    // account: see background-tasks.ts.
    backgroundTasks: { handler: runAfterResponse },
  },
  session: {
    modelName: "UserAuthSession",
    expiresIn: 60 * 60 * 24 * 30, // 30 days, matching GoTrue refresh longevity
    updateAge: 60 * 60 * 24,
    cookieCache: {
      enabled: true,
      maxAge: 5 * 60,
    },
  },
  // Table names are overridden away from Better Auth's defaults (user,
  // session, ...) so the auth tables read unambiguously next to the platform
  // tables — most importantly no `user` table case-colliding with `User`.
  account: {
    modelName: "UserAuthAccount",
  },
  verification: {
    modelName: "UserAuthVerification",
  },
  emailAndPassword: {
    enabled: true,
    // The 12-char policy has to hold on the raw Better Auth endpoints too
    // (/sign-up/email, /reset-password, /change-password) — the signup server
    // action's zod schema only guards the form path, so a direct POST would
    // otherwise slip a 6-char password through. minPasswordLength is checked
    // when a password is *set* (sign-up / reset / change), never on sign-in,
    // so this does NOT lock out migrated users whose old password is shorter.
    minPasswordLength: AUTH_PASSWORD_MIN_LENGTH,
    // A password reset kicks every active session, matching the previous
    // flow's signOut({ scope: "global" }) — the standard defense when a
    // user resets their password to evict a stolen session.
    revokeSessionsOnPasswordReset: true,
    requireEmailVerification,
    // Only called with requireEmailVerification on, for a sign-up whose
    // address already has an account: see existing-user-sign-up.ts.
    onExistingUserSignUp: async ({ user }) => {
      await emailRepeatSignUp({
        user,
        getAuthContext,
        hasPlatformUser,
      });
    },
    password: {
      // bcrypt instead of Better Auth's default scrypt so password hashes
      // migrated from Supabase GoTrue keep verifying without a reset.
      hash: (password) => hash(password, AUTH_PASSWORD_BCRYPT_COST),
      verify: ({ hash: hashValue, password }) => compare(password, hashValue),
    },
    // Without the record the link still resets the password, it just doesn't
    // verify the address (reset-link-address.ts).
    sendResetPassword: async ({ user, url, token }) => {
      await getAuthContext()
        .then((context) =>
          recordResetLinkAddress(context, {
            token,
            userId: user.id,
            email: user.email,
            expiresInSeconds: RESET_LINK_EXPIRES_IN_SECONDS,
          }),
        )
        .catch((error: unknown) => {
          console.error("Failed to record where a reset link was sent", {
            error: error instanceof Error ? error.message : String(error),
          });
        });
      await sendAuthEmail({
        to: user.email,
        type: "reset_password",
        url: withResetCallback(url),
      });
    },
  },
  emailVerification: {
    // Better Auth gates sendOnSignIn on requireEmailVerification itself. An
    // unverified password user who signs in is sent a fresh link rather than a
    // dead-end 403, so accounts created before the flag was flipped get in.
    sendOnSignIn: true,
    // Not gated by Better Auth: with the flag off, a link from
    // /send-verification-email would sign in whoever opens it.
    autoSignInAfterVerification: requireEmailVerification,
    expiresIn: emailVerificationExpiresIn,
    // Throttled per address, except for the resend button's own route: see
    // verification-link.ts.
    sendVerificationEmail: async ({ user, url }, request) => {
      await sendVerificationLink({
        user,
        url,
        request,
        getAuthContext,
        hasPlatformUser,
        requireEmailVerification,
      });
    },
  },
  user: {
    modelName: "UserAuthIdentity",
    // Before a provider sign-in joins an account or creates one: one that
    // can't vouch for its address waits on a code emailed there.
    validateUserInfo: requireSignInCode,
    additionalFields: {
      // Onboarding's "What should I call you?" answer; surfaced to
      // consumers as user_metadata.preferred_name (see mapSessionUser).
      preferredName: {
        type: "string",
        required: false,
      },
    },
    changeEmail: {
      // Off by default in Better Auth; the settings page's email form
      // depends on it. Verified users (the migration carries Supabase's
      // email_confirmed_at across as emailVerified) approve the change via a
      // confirmation link sent to their CURRENT address. That's the
      // anti-takeover protection Supabase's secure-email-change gave us, so
      // the backend mailer (Postmark) must be configured for it to work in
      // production. An unverified user's change applies at once only with
      // email verification off; with it on, it waits for the link Better Auth
      // mails the new address. `sendChangeEmailVerification` is NOT a Better
      // Auth key; the real ones are `sendChangeEmailConfirmation` (verified
      // path) + `updateEmailWithoutVerification` (unverified path).
      enabled: true,
      updateEmailWithoutVerification: !requireEmailVerification,
      sendChangeEmailConfirmation: async ({
        user,
        newEmail,
        url,
      }: {
        user: { email: string };
        newEmail: string;
        url: string;
        token: string;
      }) => {
        await sendAuthEmail({
          to: user.email,
          type: "change_email",
          url,
          newEmail,
        });
      },
    },
  },
  socialProviders: getSocialProviders(),
  plugins: [
    admin(),
    ...appleOAuth(),
    nativeSessionBearer(),
    jwt({
      schema: {
        jwks: { modelName: "UserAuthJwks" },
      },
      // Shared with mintServiceToken, so the two never disagree on the key.
      ...SIGNING_KEY_OPTIONS,
      jwt: {
        issuer: baseURL,
        // The Python backend validates `aud == "authenticated"` — the same
        // audience Supabase GoTrue used, so old and new tokens are
        // interchangeable during the migration window.
        audience: "authenticated",
        expirationTime: "1h",
        definePayload: ({ user, session }) => ({
          sid: session.id,
          email: user.email,
          role: user.role === "admin" ? "admin" : "authenticated",
          user_metadata: { name: user.name },
        }),
      },
    }),
    supabaseBridge(),
    signInCode(),
    // Must be last so cookies set inside server actions stick.
    nextCookies(),
  ],
});

// Better Auth hands the hooks above the user alone; this reaches back into the
// instance they belong to, once it exists.
async function getAuthContext(): Promise<ResetLinkContext> {
  return auth.$context;
}

// Team addresses sign up through Google (team-email-policy.ts), and the
// env-driven sign-up gate (signup-gate.ts) phrases its message so the
// frontend `isWaitlistError()` maps it to the existing "not allowed" modal.
function assertSignUpPolicy(email: string, ctx: { path?: string } | null) {
  assertTeamEmailUsesGoogle(email, ctx);
  const decision = isSignupAllowed(email, readSignupGateConfig());
  if (!decision.allowed) {
    throw new APIError("FORBIDDEN", {
      code: SIGN_UP_NOT_ALLOWED_CODE,
      message: decision.reason ?? "Signups are not allowed.",
    });
  }
}

// With AUTH_ENFORCE_ALLOWLIST_ON_SIGN_IN on, an account whose address isn't on
// the allowlist gets no session, however it signs in (signup-gate.ts).
async function assertSignInPolicy(
  userId: string,
  ctx: NonNullable<HookContext>,
) {
  const config = readSignupGateConfig();
  if (!holdsSignInsToAllowlist(config)) return;
  const user = await ctx.context?.internalAdapter?.findUserById(userId);
  if (user && isSignInAllowed(user.email, config)) return;
  throw new APIError("FORBIDDEN", {
    code: SIGN_IN_NOT_ALLOWED_CODE,
    message: SIGN_IN_NOT_ALLOWED_MESSAGE,
  });
}

// The session a hook's endpoint will see, a bearer token included: hooks.before
// runs ahead of the bearer plugin's own.
async function readSession(ctx: { headers?: Headers }) {
  return auth.api.getSession({
    headers: ctx.headers ?? new Headers(),
    query: { disableCookieCache: true, disableRefresh: true },
  });
}

async function assertEmailChangePolicy(
  ctx: { path?: string; headers?: Headers },
  newEmail: string,
) {
  if (!isTeamEmail(newEmail)) return;
  const session = await readSession(ctx);
  if (!session || session.user.emailVerified === true) return;
  assertTeamEmailUsesGoogle(newEmail, ctx);
}

// IP and email-domain blocks from /admin/users (access-blocks.ts) and the ban
// record of an erased, banned account (ban-record.ts) answer before the
// disposable list, so an admin's block keeps its message.
async function assertEmailSignUpAllowed(
  email: string,
  ipAddress: string | null,
) {
  await assertSignUpAllowed(authDbPool, { email, ipAddress });
  await assertNotBannedAddress(email);
  const dns = sharedLookups();
  await assertNotDisposableEmail(email, { dns });
  await assertEmailHasMailServer(email, { dns });
}
