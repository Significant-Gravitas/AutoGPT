import { useToast } from "@/components/molecules/Toast/use-toast";
import { authClient } from "@/lib/auth/client";
import { getEmailVerificationCallbackURL } from "@/lib/auth/email-verification";
import {
  UNDELIVERABLE_EMAIL_CODE,
  UNDELIVERABLE_EMAIL_HINT,
  UNDELIVERABLE_EMAIL_TITLE,
} from "@/lib/auth/undeliverable-email";
import { useEffect, useState } from "react";

// Better Auth allows 3 verification emails per IP a minute.
// Documented in docs/platform/rate-limits.md: update it with any change here.
export const RESEND_COOLDOWN_SECONDS = 60;

interface Args {
  email: string;
  next?: string | null;
  marketingOptOut?: boolean;
  // One already went out, so the first press waits like the later ones.
  startsCoolingDown?: boolean;
}

export function useSendVerificationEmail({
  email,
  next,
  marketingOptOut,
  startsCoolingDown = false,
}: Args) {
  const { toast } = useToast();
  const [cooldown, setCooldown] = useState(
    startsCoolingDown ? RESEND_COOLDOWN_SECONDS : 0,
  );
  const [isSending, setIsSending] = useState(false);

  useEffect(() => {
    if (cooldown <= 0) return;
    const timer = setTimeout(() => setCooldown((value) => value - 1), 1000);
    return () => clearTimeout(timer);
  }, [cooldown]);

  // Whether the email went out.
  async function send() {
    setIsSending(true);
    try {
      // Through the HTTP route rather than a server action so Better Auth's
      // per-IP rate limit applies.
      const { error } = await authClient.sendVerificationEmail({
        email,
        callbackURL: getEmailVerificationCallbackURL({ next, marketingOptOut }),
      });
      if (error?.code === UNDELIVERABLE_EMAIL_CODE) {
        toast({
          title: UNDELIVERABLE_EMAIL_TITLE,
          description: UNDELIVERABLE_EMAIL_HINT,
          variant: "destructive",
        });
        return false;
      }
      if (error) {
        showSendFailed(error.status === 429);
        return false;
      }
    } catch {
      // A network failure throws instead of answering with an error.
      showSendFailed(false);
      return false;
    } finally {
      setIsSending(false);
    }

    setCooldown(RESEND_COOLDOWN_SECONDS);
    toast({ title: `Email sent to ${email}`, variant: "success" });
    return true;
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

  return { cooldown, isSending, canSend: cooldown <= 0 && !isSending, send };
}
