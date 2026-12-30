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
import { environment } from "@/services/environment";
import { useSearchParams } from "next/navigation";
import { LoadingSignup } from "./components/LoadingSignup";
import { SignupLegalLine } from "./components/SignupLegalLine";
import { SignupMarketingPanel } from "./components/SignupMarketingPanel";
import { useSignupPage } from "./useSignupPage";

export const dynamic = "force-dynamic";

export default function SignupPage() {
  const searchParams = useSearchParams();
  const nextUrl = searchParams.get("next");
  const loginHref = nextUrl
    ? `/login?next=${encodeURIComponent(nextUrl)}`
    : "/login";

  const {
    form,
    formRef,
    feedback,
    nextUrl: safeNextUrl,
    verificationEmail,
    isLoggedIn,
    isCheckingSession,
    isHydrated,
    isLoading,
    isGoogleLoading,
    isMicrosoftLoading,
    isMicrosoftEnabled,
    isSigningUp,
    isCloudEnv,
    showNotAllowedModal,
    optedOut,
    handleSubmit,
    handleToggleMarketingOptOut,
    handleProviderSignup,
    connectFallback,
    handleCloseNotAllowedModal,
    handleStartAgain,
  } = useSignupPage();

  if (isCheckingSession || isLoggedIn) {
    return <LoadingSignup />;
  }

  if (verificationEmail) {
    return (
      <AuthSplitLayout marketing={<SignupMarketingPanel />}>
        <CheckYourInbox
          email={verificationEmail}
          reason="signup"
          next={safeNextUrl}
          marketingOptOut={optedOut}
          onBack={handleStartAgain}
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
            name="name"
            render={({ field }) => (
              <Input
                id={field.name}
                label="What may we call you?"
                hint="Optional"
                placeholder="Your first name or a nickname"
                type="text"
                autoComplete="given-name"
                spellCheck={false}
                maxLength={50}
                error={form.formState.errors.name?.message}
                {...field}
              />
            )}
          />
          <FormField
            control={form.control}
            name="email"
            render={({ field }) => (
              <Input
                id={field.name}
                label="Email"
                placeholder="name@company.com"
                type="email"
                autoComplete="email"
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
                placeholder="Create a password"
                type="password"
                autoComplete="new-password"
                error={form.formState.errors.password?.message}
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
            {isLoading ? "Signing up..." : "Sign up"}
          </Button>
        </form>

        {isCloudEnv || isMicrosoftEnabled ? (
          <>
            <AuthDivider />
            <div className="flex w-full flex-col gap-3">
              {isCloudEnv ? (
                <GoogleOAuthButton
                  onClick={() => handleProviderSignup("google")}
                  isLoading={isGoogleLoading}
                  disabled={!isHydrated || isLoading || isMicrosoftLoading}
                />
              ) : null}
              {isMicrosoftEnabled ? (
                <MicrosoftOAuthButton
                  onClick={() => handleProviderSignup("microsoft")}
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
                  handleProviderSignup(connectFallback, { connect: false })
                }
              />
            ) : null}
          </>
        ) : null}

        <SignupLegalLine
          optedOut={optedOut}
          onToggle={handleToggleMarketingOptOut}
          disabled={isSigningUp}
        />

        <AuthFeedback
          type="signup"
          message={feedback}
          isError={!!feedback}
          behaveAs={environment.getBehaveAs()}
        />
      </FormProvider>

      <MobileWarningBanner />
      <EmailNotAllowedModal
        isOpen={showNotAllowedModal}
        onClose={handleCloseNotAllowedModal}
      />
    </AuthSplitLayout>
  );
}
