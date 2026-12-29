import { useEffect } from "react";
import { useSendVerificationEmail } from "../useSendVerificationEmail";
import { CHECK_YOUR_INBOX_HEADING_ID } from "./helpers";

interface Args {
  email: string;
  next?: string | null;
  marketingOptOut?: boolean;
}

export function useCheckYourInbox({ email, next, marketingOptOut }: Args) {
  // One went out the moment this screen appeared.
  const { cooldown, isSending, canSend, send } = useSendVerificationEmail({
    email,
    next,
    marketingOptOut,
    startsCoolingDown: true,
  });

  useEffect(() => {
    document.getElementById(CHECK_YOUR_INBOX_HEADING_ID)?.focus();
  }, []);

  return {
    cooldown,
    isResending: isSending,
    canResend: canSend,
    handleResend: send,
  };
}
