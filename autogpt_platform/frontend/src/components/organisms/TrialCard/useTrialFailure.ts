import { isVerifiedEmailRequiredError } from "@/lib/auth/verified-email";
import { useState } from "react";

interface Failure {
  userID: string;
  message: string;
  needsVerifiedEmail: boolean;
}

interface ReportArgs {
  userID: string;
  error: unknown;
  fallback: string;
}

export function useTrialFailure(userID: string | undefined) {
  const [failure, setFailure] = useState<Failure | null>(null);

  function reportFailure({ userID, error, fallback }: ReportArgs) {
    setFailure({
      userID,
      message: error instanceof Error ? error.message : fallback,
      needsVerifiedEmail: isVerifiedEmailRequiredError(error),
    });
  }

  const own = failure && failure.userID === userID ? failure : null;

  return {
    error: own ? own.message : null,
    needsVerifiedEmail: Boolean(own?.needsVerifiedEmail),
    clearFailure: () => setFailure(null),
    reportFailure,
  };
}
