"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { useSendVerificationEmail } from "../useSendVerificationEmail";

interface Props {
  email: string;
  // Where a verification link brings them back to. With verification required,
  // an account already in use is mailed a link that sets its password instead
  // (lib/auth/verification-link.ts), which ends at the login page.
  next: string;
}

// The way on from a refusal that asks for a verified email address.
export function VerifyEmailAction({ email, next }: Props) {
  const [isSent, setIsSent] = useState(false);
  const { cooldown, isSending, canSend, send } = useSendVerificationEmail({
    email,
    next,
  });

  async function handleSend() {
    if (await send()) setIsSent(true);
  }

  return (
    <div className="flex flex-col items-center gap-2">
      {isSent ? (
        <Text variant="small" tone="secondary" align="center" role="status">
          We sent an email to {email}. Open the link in it to verify your
          address. If it asks for a new password, set one and log in with it.
          Then come back to this invitation and accept it.
        </Text>
      ) : null}
      <Button
        type="button"
        variant="secondary"
        size="small"
        loading={isSending}
        disabled={!canSend}
        onClick={handleSend}
      >
        {cooldown > 0
          ? `Resend email in ${cooldown}s`
          : isSent
            ? "Resend email"
            : "Verify email address"}
      </Button>
    </div>
  );
}
