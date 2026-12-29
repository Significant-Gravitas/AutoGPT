import type { ReactNode } from "react";
import { FormProvider } from "react-hook-form";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { AuthDivider } from "@/components/auth/AuthSplitLayout/AuthDivider";
import { EmailNotAllowedModal } from "@/components/auth/EmailNotAllowedModal";
import { GoogleOAuthButton } from "@/components/auth/GoogleOAuthButton";
import { MicrosoftOAuthButton } from "@/components/auth/MicrosoftOAuthButton";
import { SignInWithoutConnecting } from "@/components/auth/SignInWithoutConnecting";
import { FormField } from "@/components/molecules/Form/Form";
import { cn } from "@/lib/utils";

import type { useSignupForm } from "./useSignupForm";

const EMAIL_NOTE_ID = "signup-email-note";

interface Props {
  signup: ReturnType<typeof useSignupForm>;
  submitLabel: string;
  submittingLabel: string;
  dividerLabel?: string;
  /** For a card: Google and Microsoft in one row, by their names alone, and
   *  less room above the button. */
  isCompact?: boolean;
  /** What is wrong with the address, under its field. */
  emailNote?: ReactNode;
  /** What follows the ways to sign up. */
  children: ReactNode;
}

export function SignupForm({
  signup,
  submitLabel,
  submittingLabel,
  dividerLabel,
  isCompact = false,
  emailNote,
  children,
}: Props) {
  const { form, connectFallback } = signup;
  const isBusy =
    !signup.isHydrated ||
    signup.isLoading ||
    signup.isGoogleLoading ||
    signup.isMicrosoftLoading;
  const hasTwoProviders = signup.isCloudEnv && signup.isMicrosoftEnabled;

  return (
    <FormProvider {...form}>
      {/* A submit before the page hydrates (a password manager's) posts
          what was typed rather than putting it in the URL. */}
      <form
        ref={signup.formRef}
        method="post"
        onSubmit={signup.handleSubmit}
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
              autoComplete="email"
              aria-describedby={emailNote ? EMAIL_NOTE_ID : undefined}
              error={form.formState.errors.email?.message}
              {...field}
            />
          )}
        />
        {emailNote ? (
          <div id={EMAIL_NOTE_ID} role="alert" className="-mt-5 mb-3">
            {emailNote}
          </div>
        ) : null}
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
          loading={signup.isLoading}
          disabled={
            !signup.isHydrated ||
            signup.isGoogleLoading ||
            signup.isMicrosoftLoading
          }
          type="submit"
          className={cn("w-full", !isCompact && "mt-6")}
        >
          {signup.isLoading ? submittingLabel : submitLabel}
        </Button>
      </form>

      {signup.isCloudEnv || signup.isMicrosoftEnabled ? (
        <>
          <AuthDivider label={dividerLabel} />
          <div
            className={cn(
              "flex w-full flex-col gap-3",
              isCompact && hasTwoProviders && "grid grid-cols-2",
            )}
          >
            {signup.isCloudEnv ? (
              <GoogleOAuthButton
                onClick={() => signup.handleProviderSignup("google")}
                isLoading={signup.isGoogleLoading}
                disabled={isBusy && !signup.isGoogleLoading}
                isShort={isCompact}
              />
            ) : null}
            {signup.isMicrosoftEnabled ? (
              <MicrosoftOAuthButton
                onClick={() => signup.handleProviderSignup("microsoft")}
                isLoading={signup.isMicrosoftLoading}
                disabled={isBusy && !signup.isMicrosoftLoading}
                isShort={isCompact}
              />
            ) : null}
          </div>
          {connectFallback ? (
            <SignInWithoutConnecting
              provider={connectFallback}
              disabled={isBusy}
              onSignIn={() =>
                signup.handleProviderSignup(connectFallback, {
                  connect: false,
                })
              }
            />
          ) : null}
        </>
      ) : null}

      {children}

      <EmailNotAllowedModal
        isOpen={signup.showNotAllowedModal}
        onClose={signup.handleCloseNotAllowedModal}
      />
    </FormProvider>
  );
}
