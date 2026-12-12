"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { VERIFY_EMAIL_TO_CONTINUE } from "@/lib/auth/verified-email";
import { useVerifyEmailNotice } from "./useVerifyEmailNotice";

export function VerifyEmailNotice() {
  const { cooldown, isResending, canResend, resend } = useVerifyEmailNotice();
  return (
    <div
      role="alert"
      data-slot="verify-email-notice"
      className="mt-3 flex flex-col items-start gap-1"
    >
      <Text variant="body-sm" tone="error">
        {VERIFY_EMAIL_TO_CONTINUE}
      </Text>
      <Button
        variant="link"
        size="inline"
        onClick={resend}
        loading={isResending}
        disabled={!canResend}
      >
        {cooldown > 0
          ? `Resend verification email (${cooldown}s)`
          : "Resend verification email"}
      </Button>
    </div>
  );
}
