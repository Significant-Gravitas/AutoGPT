import { useHasSessionCookie } from "@/components/auth/SessionCookieProvider";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useCaptureMarketingPrompt } from "@/hooks/useCaptureMarketingPrompt";
import { useServerRenderedForm } from "@/hooks/useServerRenderedForm";
import {
  getAuthDeepLink,
  sanitizeAuthNext,
  withAuthTracking,
} from "@/lib/auth-redirect";
import { providerCallbackPath } from "@/lib/auth/provider-callback";
import { callServerAction } from "@/lib/auth/deployment-reload";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { setMarketingOptOutFlag } from "@/services/analytics/marketing-opt-out-cookie";
import { trackSignupMarketingOptOut } from "@/services/analytics/signup-analytics";
import { environment } from "@/services/environment";
import { LoginProvider, signupFormSchema } from "@/types/auth";
import { zodResolver } from "@hookform/resolvers/zod";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { useForm } from "react-hook-form";
import z from "zod";
import { signup as signupAction } from "./actions";
import { isTeamEmail } from "@/lib/auth/team-email";
import { clearImpersonationEverywhere } from "@/lib/impersonation";
import { rememberConnectAttempt } from "@/lib/auth/connect-attempt";
import { useConnectFallback } from "@/components/auth/useConnectFallback";
import { usePageRestored } from "@/components/auth/usePageRestored";

export function useSignupPage() {
  useCaptureMarketingPrompt();

  const { user, isUserLoading, isLoggedIn } = useAuth();
  const hasSessionCookie = useHasSessionCookie();
  const [hasInitializedAuth, setHasInitializedAuth] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const { toast } = useToast();
  const router = useRouter();
  const searchParams = useSearchParams();
  const connectFallback = useConnectFallback();
  const [isLoading, setIsLoading] = useState(false);
  const [isSigningUp, setIsSigningUp] = useState(false);
  const [loadingProvider, setLoadingProvider] = useState<LoginProvider | null>(
    null,
  );
  // Back from the provider can bring the page back as it was left, still
  // starting that sign-up.
  usePageRestored(() => {
    setLoadingProvider(null);
    setIsSigningUp(false);
  });
  const [showNotAllowedModal, setShowNotAllowedModal] = useState(false);
  const [verificationEmail, setVerificationEmail] = useState<string | null>(
    null,
  );
  const isCloudEnv = environment.isCloud();
  const loadingResetTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const isMounted = useRef(false);

  // Same-origin redirect target; off-site values are dropped so a crafted
  // `/signup?next=https://phishing.site` cannot redirect users elsewhere.
  const rawNext = searchParams.get("next");
  const nextUrl = getAuthDeepLink(rawNext);
  // Round trips (Google, the verification email) carry the whole safe `next`;
  // /auth/callback decides from it, tracking params included.
  const safeNext = sanitizeAuthNext(rawNext);

  useEffect(() => {
    isMounted.current = true;
    return () => {
      isMounted.current = false;
      if (loadingResetTimer.current) clearTimeout(loadingResetTimer.current);
    };
  }, []);

  useEffect(() => {
    if (!isUserLoading) {
      setHasInitializedAuth(true);
    }
  }, [isUserLoading]);

  // Only honour explicit `?next=` deep links here. Generic "already logged in
  // on /signup, get me out" is handled by OnboardingProvider so the user lands
  // straight on /onboarding or /copilot. Otherwise we'd bounce
  // /signup → / → /copilot → /onboarding, and each hop renders before the next
  // redirect — that intermediate /copilot render is the flash users see.
  useEffect(() => {
    if (isLoggedIn && !isSigningUp && nextUrl) {
      router.replace(nextUrl);
    }
  }, [isLoggedIn, isSigningUp, nextUrl, router]);

  const form = useForm<
    z.input<typeof signupFormSchema>,
    unknown,
    z.output<typeof signupFormSchema>
  >({
    resolver: zodResolver(signupFormSchema),
    defaultValues: {
      email: "",
      password: "",
      marketingOptOut: false,
    },
  });
  const { formRef, isHydrated } = useServerRenderedForm(form);

  function handleToggleMarketingOptOut() {
    if (isSigningUp) return;
    const optOut = !form.getValues("marketingOptOut");
    form.setValue("marketingOptOut", optOut, { shouldDirty: true });
    if (optOut) trackSignupMarketingOptOut();
  }

  async function handleProviderSignup(
    provider: LoginProvider,
    { connect }: { connect?: boolean } = {},
  ) {
    setLoadingProvider(provider);
    setIsSigningUp(true);
    // Leftover impersonation (expired admin session, pre-fix cookie) would 403 a non-admin.
    clearImpersonationEverywhere();

    try {
      // Include next URL in OAuth flow if present
      const fullCallbackUrl = `${window.location.origin}${providerCallbackPath(provider, safeNext)}`;

      setMarketingOptOutFlag(form.getValues("marketingOptOut") ?? false);

      const response = await fetch("/api/auth/login/with-provider", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider,
          redirectTo: fullCallbackUrl,
          connect,
        }),
      });

      if (!response.ok) {
        const { error } = await response.json();

        if (error === "not_allowed") {
          setShowNotAllowedModal(true);
          setIsSigningUp(false);
          return;
        }

        throw new Error(error || "Failed to start OAuth flow");
      }

      const { url, connecting } = await response.json();
      if (connecting) rememberConnectAttempt(provider);
      if (url) window.location.href = url as string;
    } catch (error) {
      setLoadingProvider(null);
      setIsSigningUp(false);
      toast({
        title:
          error instanceof Error ? error.message : "Failed to start OAuth flow",
        variant: "destructive",
      });
    }
  }

  async function handleSignup(data: z.output<typeof signupFormSchema>) {
    // The server action records this signup's choice; the cookie is only for
    // the Google round trip. Clear it so neither this choice nor one left from
    // an abandoned Google attempt is applied to a later Google sign-in.
    setMarketingOptOutFlag(false);
    setIsLoading(true);

    if (isTeamEmail(data.email)) {
      toast({
        title:
          "Please use Google SSO to create an account using an AutoGPT email.",
        variant: "default",
      });

      setIsLoading(false);
      return;
    }

    setIsSigningUp(true);
    clearImpersonationEverywhere();

    try {
      const result = await useAuthStore
        .getState()
        .runSignIn(() =>
          callServerAction(() =>
            signupAction(
              data.email,
              data.password,
              data.marketingOptOut,
              safeNext,
            ),
          ),
        );

      if (!result.success) {
        if (result.error === "user_already_exists") {
          setFeedback("User with this email already exists");
          setIsSigningUp(false);
          return;
        }
        if (result.error === "not_allowed") {
          setShowNotAllowedModal(true);
          setIsSigningUp(false);
          return;
        }

        toast({
          title: result.error || "Signup failed",
          variant: "destructive",
        });
        setIsSigningUp(false);
        return;
      }

      if (result.verificationRequired) {
        // There is no session yet, so the action recorded nothing. The emailed
        // link carries the refusal and lands on /auth/callback, which records
        // it with the terms.
        setVerificationEmail(result.email);
        setIsLoading(false);
        setIsSigningUp(false);
        return;
      }

      // The new session is in the cookies now. The store asks for it at once,
      // so the next page starts from that answer and not from one to a check
      // sent before the account existed.
      void useAuthStore.getState().refreshSession();

      // Prefer the URL's next parameter, then result.next (for onboarding), then default
      const redirectTo =
        nextUrl || withAuthTracking(result.next || "/", rawNext);
      router.replace(redirectTo);
    } catch (error) {
      setIsLoading(false);
      setIsSigningUp(false);
      toast({
        title:
          error instanceof Error
            ? error.message
            : "Unexpected error during signup",
        variant: "destructive",
      });
    } finally {
      if (loadingResetTimer.current) clearTimeout(loadingResetTimer.current);
      // A signup that settles after unmount must not leave a timer behind.
      if (isMounted.current) {
        loadingResetTimer.current = setTimeout(() => {
          setIsLoading(false);
        }, 3000);
      }
    }
  }

  function handleStartAgain() {
    setVerificationEmail(null);
    form.resetField("email");
  }

  return {
    form,
    formRef,
    feedback,
    nextUrl: safeNext,
    verificationEmail,
    isLoggedIn: !!user,
    // Without a session cookie the visitor is signed out, so the form shows at
    // once; with one, it waits for the session check.
    isCheckingSession: hasSessionCookie && !hasInitializedAuth,
    isHydrated,
    isLoading,
    isGoogleLoading: loadingProvider === "google",
    isMicrosoftLoading: loadingProvider === "microsoft",
    isMicrosoftEnabled: environment.isMicrosoftLoginEnabled(),
    isSigningUp,
    isCloudEnv,
    isUserLoading,
    showNotAllowedModal,
    optedOut: form.watch("marketingOptOut") ?? false,
    handleSubmit: form.handleSubmit(handleSignup),
    handleToggleMarketingOptOut,
    handleCloseNotAllowedModal: () => setShowNotAllowedModal(false),
    handleProviderSignup,
    connectFallback,
    handleStartAgain,
  };
}
