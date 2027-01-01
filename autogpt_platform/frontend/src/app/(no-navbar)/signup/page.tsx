"use client";

import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import AuthFeedback from "@/components/auth/AuthFeedback";
import { CheckYourInbox } from "@/components/auth/CheckYourInbox/CheckYourInbox";
import { AuthSplitLayout } from "@/components/auth/AuthSplitLayout/AuthSplitLayout";
import { SignupForm } from "@/components/auth/SignupForm/SignupForm";
import { SignupLegalLine } from "@/components/auth/SignupForm/SignupLegalLine";
import { useSignupForm } from "@/components/auth/SignupForm/useSignupForm";
import { MobileWarningBanner } from "@/components/auth/MobileWarningBanner";
import { environment } from "@/services/environment";
import { useSearchParams } from "next/navigation";
import { LoadingSignup } from "./components/LoadingSignup";
import { SignupMarketingPanel } from "./components/SignupMarketingPanel";

export const dynamic = "force-dynamic";

export default function SignupPage() {
  const searchParams = useSearchParams();
  const nextUrl = searchParams.get("next");
  const loginHref = nextUrl
    ? `/login?next=${encodeURIComponent(nextUrl)}`
    : "/login";

  const signup = useSignupForm({ next: nextUrl });

  if (signup.isCheckingSession || signup.isLoggedIn) {
    return <LoadingSignup />;
  }

  if (signup.verificationEmail) {
    return (
      <AuthSplitLayout marketing={<SignupMarketingPanel />}>
        <CheckYourInbox
          email={signup.verificationEmail}
          reason="signup"
          next={signup.nextUrl}
          marketingOptOut={signup.optedOut}
          onBack={signup.handleStartAgain}
        />
      </AuthSplitLayout>
    );
  }

  return (
    <AuthSplitLayout marketing={<SignupMarketingPanel />}>
      <div className="mb-8">
        <Text variant="h3" as="h1" tone="primary">
          Create your account
        </Text>
        <Text variant="body" tone="muted" className="mt-1">
          Already a member?{" "}
          <Link href={loginHref} variant="secondary">
            Log in
          </Link>
        </Text>
      </div>

      <SignupForm
        signup={signup}
        submitLabel="Sign up"
        submittingLabel="Signing up..."
      >
        <SignupLegalLine
          optedOut={signup.optedOut}
          onToggle={signup.handleToggleMarketingOptOut}
          disabled={signup.isSigningUp}
          className="mt-6"
        />

        <AuthFeedback
          type="signup"
          message={
            signup.isAddressTaken ? "User with this email already exists" : null
          }
          isError={signup.isAddressTaken}
          behaveAs={environment.getBehaveAs()}
        />
      </SignupForm>

      <MobileWarningBanner />
    </AuthSplitLayout>
  );
}
