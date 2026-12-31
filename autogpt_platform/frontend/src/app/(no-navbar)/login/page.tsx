"use client";
import { FormProvider } from "react-hook-form";
import { FormField } from "@/components/molecules/Form/Form";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import AuthFeedback from "@/components/auth/AuthFeedback";
import { CheckYourInbox } from "@/components/auth/CheckYourInbox/CheckYourInbox";
import { EmailNotAllowedModal } from "@/components/auth/EmailNotAllowedModal";
import { GoogleOAuthButton } from "@/components/auth/GoogleOAuthButton";
import { MicrosoftOAuthButton } from "@/components/auth/MicrosoftOAuthButton";
import { SignInWithoutConnecting } from "@/components/auth/SignInWithoutConnecting";
import { AuthDivider } from "@/components/auth/AuthSplitLayout/AuthDivider";
import { AuthSplitLayout } from "@/components/auth/AuthSplitLayout/AuthSplitLayout";
import { MobileWarningBanner } from "@/components/auth/MobileWarningBanner";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { environment } from "@/services/environment";
import { useSearchParams } from "next/navigation";
import { isInvitePath } from "@/services/org-team/invitation-link";
import { InvitationWaiting } from "./components/InvitationWaiting";
import { LoadingLogin } from "./components/LoadingLogin";
import { LoginMarketingPanel } from "./components/LoginMarketingPanel";
import { SignInCode } from "./components/SignInCode/SignInCode";
import {
  ACCOUNT_BANNED_NOTICE_COPY,
  EMAIL_VERIFICATION_NOTICE_COPY,
  signupHrefFor,
} from "./helpers";
import { useLoginPage } from "./useLoginPage";

export const dynamic = "force-dynamic";

export default function LoginPage() {
  const searchParams = useSearchParams();
  const nextUrl = searchParams.get("next");
  const {
    user,
    form,
    formRef,
    feedback,
    nextUrl: safeNextUrl,
    verificationEmail,
    verificationNotice,
    isWaitingOnCode,
    showBannedNotice,
    isLoading,
    isGoogleLoading,
    isMicrosoftLoading,
    isMicrosoftEnabled,
    isCloudEnv,
    isCheckingSession,
    isHydrated,
    showNotAllowedModal,
    handleSubmit,
    handleProviderLogin,
    connectFallback,
    handleCloseNotAllowedModal,
    handleBackToLogin,
    handleLeaveSignInCode,
  } = useLoginPage();

  const isForInvitation = isInvitePath(safeNextUrl);

  if (isCheckingSession || user) {
    return <LoadingLogin />;
  }

  if (isWaitingOnCode) {
    return (
      <AuthSplitLayout marketing={<LoginMarketingPanel />}>
        <SignInCode next={safeNextUrl} onBack={handleLeaveSignInCode} />
      </AuthSplitLayout>
    );
  }

  if (verificationEmail) {
    return (
      <AuthSplitLayout marketing={<LoginMarketingPanel />}>
        <CheckYourInbox
          email={verificationEmail}
          reason="login"
          next={safeNextUrl}
          onBack={handleBackToLogin}
        />
      </AuthSplitLayout>
    );
  }

  return (
    <AuthSplitLayout marketing={<LoginMarketingPanel />}>
      {isForInvitation ? <InvitationWaiting /> : null}

      <div className="mb-8">
        <Text variant="h3" as="h1" tone="primary">
          Log in to your account to continue
        </Text>
      </div>

      {showBannedNotice ? (
        <Alert variant="error" className="mb-6">
          <AlertDescription>{ACCOUNT_BANNED_NOTICE_COPY}</AlertDescription>
        </Alert>
      ) : null}

      {verificationNotice ? (
        <Alert className="mb-6">
          <AlertDescription>
            {EMAIL_VERIFICATION_NOTICE_COPY[verificationNotice]}
          </AlertDescription>
        </Alert>
      ) : null}

      <FormProvider {...form}>
        {/* A submit before the page hydrates (a password manager's) posts
            what was typed rather than putting it in the URL. */}
        <form
          ref={formRef}
          method="post"
          onSubmit={handleSubmit}
          className="flex w-full flex-col gap-1"
        >
          <FormField
            control={form.control}
            name="email"
            render={({ field }) => (
              <Input
                id={field.name}
                label="Email"
                placeholder="name@company.com"
                type="email"
                autoComplete="username"
                className="w-full"
                error={form.formState.errors.email?.message}
                {...field}
              />
            )}
          />
          <FormField
            control={form.control}
            name="password"
            render={({ field }) => (
              <Input
                id={field.name}
                label="Password"
                placeholder="Enter your password"
                type="password"
                autoComplete="current-password"
                error={form.formState.errors.password?.message}
                hint={
                  <Link variant="secondary" href="/reset-password">
                    Forgot password?
                  </Link>
                }
                {...field}
              />
            )}
          />

          <Button
            variant="primary"
            loading={isLoading}
            disabled={!isHydrated || isGoogleLoading || isMicrosoftLoading}
            type="submit"
            className="mt-6 w-full"
          >
            {isLoading ? "Logging in..." : "Log in"}
          </Button>
        </form>

        {isCloudEnv || isMicrosoftEnabled ? (
          <>
            <AuthDivider />
            <div className="flex w-full flex-col gap-3">
              {isCloudEnv ? (
                <GoogleOAuthButton
                  onClick={() => handleProviderLogin("google")}
                  isLoading={isGoogleLoading}
                  disabled={!isHydrated || isLoading || isMicrosoftLoading}
                />
              ) : null}
              {isMicrosoftEnabled ? (
                <MicrosoftOAuthButton
                  onClick={() => handleProviderLogin("microsoft")}
                  isLoading={isMicrosoftLoading}
                  disabled={!isHydrated || isLoading || isGoogleLoading}
                />
              ) : null}
            </div>
            {connectFallback ? (
              <SignInWithoutConnecting
                provider={connectFallback}
                disabled={
                  !isHydrated ||
                  isLoading ||
                  isGoogleLoading ||
                  isMicrosoftLoading
                }
                onSignIn={() =>
                  handleProviderLogin(connectFallback, { connect: false })
                }
              />
            ) : null}
          </>
        ) : null}

        <AuthFeedback
          type="login"
          message={feedback}
          isError={!!feedback}
          behaveAs={environment.getBehaveAs()}
        />
      </FormProvider>

      <div className="mt-6 inline-flex w-full items-center justify-center gap-1">
        <Text variant="body" weight="medium" tone="muted">
          Don&apos;t have an account?
        </Text>
        <Link href={signupHrefFor(nextUrl, safeNextUrl)} variant="secondary">
          Sign up
        </Link>
      </div>

      <MobileWarningBanner />
      <EmailNotAllowedModal
        isOpen={showNotAllowedModal}
        onClose={handleCloseNotAllowedModal}
      />
    </AuthSplitLayout>
  );
}
