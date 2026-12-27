"use client";

import { getCopilotHref } from "@/services/org-team/builder";
import Link from "next/link";

interface Props {
  text: string;
  subSessionId: string;
  scope: { organizationId: string | null; teamId: string | null };
}

/** Says the polling stopped and keeps the deep link, so the user can follow
 *  the run at its source instead of watching a spinner that never resolves. */
export function LiveNotice({ text, subSessionId, scope }: Props) {
  return (
    <p className="mt-1.5 flex flex-wrap items-center gap-1.5 text-caption text-foreground-subtle">
      {text}
      <Link
        href={getCopilotHref(subSessionId, scope.organizationId, scope.teamId)}
        className="underline underline-offset-2 hover:text-foreground-secondary"
      >
        Open sub-session
      </Link>
    </p>
  );
}
