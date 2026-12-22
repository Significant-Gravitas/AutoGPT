"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { useSendVerificationEmail } from "../useSendVerificationEmail";

interface Props {
  email: string;
  // Where the link in the email brings them back to.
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
          We sent an email to {email}. Open the link in it, then accept the
          invitation again.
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
