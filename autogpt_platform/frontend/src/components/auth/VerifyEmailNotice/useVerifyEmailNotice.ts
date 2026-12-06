import { useToast } from "@/components/molecules/Toast/use-toast";
import { authClient } from "@/lib/auth/client";
import { getEmailVerificationCallbackURL } from "@/lib/auth/email-verification";
import {
  UNDELIVERABLE_EMAIL_CODE,
  UNDELIVERABLE_EMAIL_HINT,
  UNDELIVERABLE_EMAIL_TITLE,
} from "@/lib/auth/undeliverable-email";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useEffect, useState } from "react";

// Better Auth allows 3 verification emails per IP a minute.
// Documented in docs/platform/rate-limits.md: update it with any change here.
const RESEND_COOLDOWN_SECONDS = 60;

export function useVerifyEmailNotice() {
  const email = useAuthStore((state) => state.user?.email);
  const { toast } = useToast();
  const [cooldown, setCooldown] = useState(0);
  const [isResending, setIsResending] = useState(false);

  useEffect(() => {
    if (cooldown <= 0) return;
    const timer = setTimeout(() => setCooldown((value) => value - 1), 1000);
    return () => clearTimeout(timer);
  }, [cooldown]);

  async function resend() {
    if (!email) return;
    setIsResending(true);
    try {
      // Through the HTTP route rather than a server action so Better Auth's
      // per-IP rate limit applies.
      const { error } = await authClient.sendVerificationEmail({
        email,
        callbackURL: getEmailVerificationCallbackURL(),
      });
      if (error?.code === UNDELIVERABLE_EMAIL_CODE) {
        toast({
          title: UNDELIVERABLE_EMAIL_TITLE,
          description: UNDELIVERABLE_EMAIL_HINT,
          variant: "destructive",
        });
        return;
      }
      if (error) {
        showSendFailed(error.status === 429);
        return;
      }
    } catch {
      // A network failure throws instead of answering with an error.
      showSendFailed(false);
      return;
    } finally {
      setIsResending(false);
    }

    setCooldown(RESEND_COOLDOWN_SECONDS);
    toast({ title: `Email sent to ${email}`, variant: "success" });
  }

  function showSendFailed(rateLimited: boolean) {
    toast({
      title: "We couldn't send the email",
      description: rateLimited
        ? "Too many attempts. Please try again in a few minutes."
        : "Please try again in a moment.",
      variant: "destructive",
    });
  }

  return {
    email,
    cooldown,
    isResending,
    canResend: Boolean(email) && cooldown <= 0 && !isResending,
    resend,
  };
}
