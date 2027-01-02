import { postV1GetOrCreateUser } from "@/app/api/__generated__/endpoints/auth/auth";
import { getOnboardingStatus } from "@/app/api/helpers";
import {
  getAuthDeepLink,
  sanitizeAuthNext,
  withAuthTracking,
} from "@/lib/auth-redirect";
import {
  ACCOUNT_CLOSED_PATH,
  isAccountClosedError,
} from "@/lib/auth/closed-account";
import {
  EMAIL_VERIFICATION_NOTICE_PARAM,
  type EmailVerificationNotice,
  hasMarketingOptOutParam,
} from "@/lib/auth/email-verification";
import { isPageLoad, NOT_A_PAGE_LOAD_HEADERS } from "@/lib/auth/page-loads";
import { getServerSession } from "@/lib/auth/server/getServerSession";
import { recordSignupConsent } from "@/lib/auth/server/recordSignupConsent";
import { rollbackSession } from "@/lib/auth/server/rollbackSession";
import { type SignupMethod } from "@/services/analytics/account-created-cookie";
import { markAccountCreated } from "@/services/analytics/account-created-server";
import {
  scheduleAccountCreatedGoal,
  wasAccountCreated,
} from "@/services/analytics/datafast-server";
import { takeMarketingOptOutFlag } from "@/services/analytics/marketing-opt-out-server";
import { getRequestCookieConsentReport } from "@/services/consent/consent-server";
import { revalidatePath } from "next/cache";
import { NextResponse } from "next/server";

// Post-OAuth landing page, not the OAuth exchange. Better Auth's built-in
// /api/auth/callback/{provider} does the code exchange and sets the session
// cookie, then redirects here because this is the `callbackURL` we hand it in
// /api/auth/login/with-provider. So by the time we run, the session already
// exists and we only provision the backend user and decide where to send them.
//
// An email verification link lands here too (`?method=email`, see
// lib/auth/email-verification.ts) after the verify link's confirm page has
// signed the user in, so a verified email sign-up is provisioned and counted
// here, once.
function getPublicOrigin(requestOrigin: string) {
  const configuredURL =
    process.env.BETTER_AUTH_URL || process.env.NEXT_PUBLIC_FRONTEND_BASE_URL;
  if (!configuredURL) return requestOrigin;

  try {
    const url = new URL(configuredURL);
    return url.protocol === "http:" || url.protocol === "https:"
      ? url.origin
      : requestOrigin;
  } catch {
    return requestOrigin;
  }
}

function getSignupMethod(searchParams: URLSearchParams): SignupMethod {
  if (searchParams.get("method") === "email") return "email";
  return searchParams.get("provider") === "microsoft" ? "microsoft" : "google";
}

// Better Auth redirects here without a session when the link is expired,
// invalid or already used (`?error=`), and when the address was already
// verified. Either way the user can log in: an unverified account is sent a
// fresh link from the login form.
function getEmailVerificationLoginPath(searchParams: URLSearchParams) {
  const notice: EmailVerificationNotice = searchParams.get("error")
    ? "expired"
    : "verified";
  const params = new URLSearchParams({
    [EMAIL_VERIFICATION_NOTICE_PARAM]: notice,
  });
  const next = sanitizeAuthNext(searchParams.get("next"));
  if (next) params.set("next", next);
  return `/login?${params.toString()}`;
}

export async function GET(request: Request) {
  // Only ever reached as a page: a redirect from Better Auth, or our own
  // login page sending the browser here.
  if (!isPageLoad(request.headers)) {
    return NextResponse.json(
      { error: "Open this link in your browser." },
      { status: 403, headers: NOT_A_PAGE_LOAD_HEADERS },
    );
  }

  const { searchParams, origin: requestOrigin } = new URL(request.url);
  const publicOrigin = getPublicOrigin(requestOrigin);
  const signupMethod = getSignupMethod(searchParams);

  let next = "/copilot";

  const session = await getServerSession();

  if (session?.user) {
    try {
      const createUserResponse = await postV1GetOrCreateUser(
        await getRequestCookieConsentReport(),
      );
      // Consumed once the user exists, new or returning, so it applies to
      // this sign-in only. Not taken before provisioning succeeds: a failure
      // redirects to /error and the retry must still carry the refusal.
      // Never throws, so it can't reach the rollback below.
      const cookieOptOut = await takeMarketingOptOutFlag();
      const accountCreated = wasAccountCreated(createUserResponse);
      // An email sign-up's refusal comes in its verification link. Only the
      // account the link creates takes it, so a crafted link can't change an
      // existing account.
      const marketingOptOut =
        cookieOptOut ||
        (accountCreated &&
          signupMethod === "email" &&
          hasMarketingOptOutParam(searchParams));
      if (accountCreated) {
        await scheduleAccountCreatedGoal(signupMethod);
        await markAccountCreated(signupMethod);
      }
      // A returning account that opted out on /signup before continuing with
      // Google records the refusal too: the page has already told them they
      // won't get marketing emails. Never throws, so a failed consent write
      // can't reach the rollback below or change where the user lands.
      if (accountCreated || marketingOptOut) {
        await recordSignupConsent({
          userID: session.user.id,
          marketingOptOut,
        });
      }

      const { shouldShowOnboarding } = await getOnboardingStatus();
      // Prefer a sanitized ?next (relative paths only — getAuthDeepLink drops
      // absolute and protocol-relative values, so a crafted ?next can't
      // open-redirect the user off-site); otherwise route by onboarding state.
      // Resolve the final target BEFORE revalidating so we revalidate the page
      // the user actually lands on.
      const rawNext = searchParams.get("next");
      next =
        getAuthDeepLink(rawNext) ??
        withAuthTracking(
          shouldShowOnboarding ? "/onboarding" : "/copilot",
          rawNext,
        );
      // A cache tag is the path alone; a query would make this a no-op.
      revalidatePath(next.split(/[?#]/)[0], "layout");
    } catch (createUserError) {
      // An account its owner deleted: signing in is how they keep it, so the
      // session stays and they see when it will be erased.
      if (isAccountClosedError(createUserError)) {
        return NextResponse.redirect(`${publicOrigin}${ACCOUNT_CLOSED_PATH}`);
      }
      console.error("Error creating user:", createUserError);

      // Better Auth already set the session cookie before redirecting here, so
      // a provisioning failure would otherwise leave the browser "logged in"
      // with no backend user. Revoke the session to match login/signup, which
      // both rollbackSession on the same failure.
      await rollbackSession();

      // Handle ApiError from the backend API client
      if (
        createUserError &&
        typeof createUserError === "object" &&
        "status" in createUserError
      ) {
        const apiError = createUserError as { status: number };

        if (apiError.status === 401) {
          // Authentication issues - token missing/invalid
          return NextResponse.redirect(
            `${publicOrigin}/error?message=auth-token-invalid`,
          );
        } else if (apiError.status >= 500) {
          // Server/database errors
          return NextResponse.redirect(
            `${publicOrigin}/error?message=server-error`,
          );
        } else if (apiError.status === 429) {
          // Rate limiting
          return NextResponse.redirect(
            `${publicOrigin}/error?message=rate-limited`,
          );
        }
      }

      // Handle network/fetch errors
      if (
        createUserError instanceof TypeError &&
        createUserError.message.includes("fetch")
      ) {
        return NextResponse.redirect(
          `${publicOrigin}/error?message=network-error`,
        );
      }

      // Generic user creation failure
      return NextResponse.redirect(
        `${publicOrigin}/error?message=user-creation-failed`,
      );
    }

    return NextResponse.redirect(`${publicOrigin}${next}`);
  }

  if (signupMethod === "email") {
    return NextResponse.redirect(
      `${publicOrigin}${getEmailVerificationLoginPath(searchParams)}`,
    );
  }

  // return the user to an error page with instructions
  return NextResponse.redirect(`${publicOrigin}/auth/auth-code-error`);
}
