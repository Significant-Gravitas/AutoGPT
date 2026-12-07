"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { ExpertIdentityDetails } from "@/components/molecules/ExpertIdentityDetails/ExpertIdentityDetails";
import { cn } from "@/lib/utils";
import { getExpertRoleLabel } from "@/services/experts/expert-role-label";
import type { ExpertIdentity } from "../../../useExpertMap";
import { ExpertAvatar } from "./ExpertAvatar/ExpertAvatar";

// Otto's product-facing title when a session carries no expert identity.
const DEFAULT_EXPERT_ROLE = "Head of AI";

interface Props {
  expertIdentity?: ExpertIdentity | null;
  /** The roster has not settled yet for an expert-scoped session. */
  isResolvingExpertIdentity?: boolean;
  /** Name and title on one line, for a slim bar. */
  inline?: boolean;
  /** False inside a control that already takes focus and names itself,
   *  such as the header's profile button: one tab stop, not two. */
  focusable?: boolean;
  className?: string;
}

/** Who the thread is with: the expert's avatar, name and title, or Otto's.
 *  While the roster loads it shows a quiet placeholder rather than Otto's
 *  identity, which would be wrong for an expert session. */
export function ThreadIdentity({
  expertIdentity,
  isResolvingExpertIdentity = false,
  inline = false,
  focusable = true,
  className,
}: Props) {
  const isResolving = isResolvingExpertIdentity && !expertIdentity;
  const name = expertIdentity?.name ?? "Otto";
  const role = expertIdentity?.role ?? DEFAULT_EXPERT_ROLE;
  const jobTitle = expertIdentity?.jobTitle;
  const roleLabel = jobTitle || getExpertRoleLabel(role);

  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger asChild>
          <div
            tabIndex={focusable ? 0 : undefined}
            aria-label={
              isResolving ? "Loading expert" : `${name} — ${roleLabel}`
            }
            className={cn(
              "flex min-w-0 items-center rounded-pill whitespace-nowrap",
              inline ? "gap-2.5" : "gap-2",
              className,
            )}
          >
            <ExpertAvatar
              name={name}
              avatarUrl={expertIdentity?.avatarUrl ?? null}
              color={expertIdentity?.color}
              isAutopilot={!expertIdentity && !isResolving}
              isLoading={isResolving}
              size={inline ? "bar" : "md"}
            />
            {isResolving ? (
              <Skeleton className="h-3.5 w-16 rounded" />
            ) : inline ? (
              <span className="flex min-w-0 items-center gap-2">
                <OverflowText
                  value={name}
                  variant="body-md"
                  weight="medium"
                  tone="primary"
                  overflow="fade"
                />
                <span
                  aria-hidden
                  className="h-3.5 w-px shrink-0 bg-border-strong"
                />
                <OverflowText
                  value={roleLabel}
                  variant="body"
                  tone="muted"
                  overflow="fade"
                />
              </span>
            ) : (
              <span className="max-w-[10rem] min-w-0">
                <ExpertIdentityDetails
                  isOtto={!expertIdentity}
                  name={name}
                  role={role}
                  jobTitle={jobTitle}
                  size="compact"
                />
              </span>
            )}
          </div>
        </TooltipTrigger>
        {isResolving || inline ? null : (
          <TooltipContent side="bottom">{roleLabel}</TooltipContent>
        )}
      </Tooltip>
    </TooltipProvider>
  );
}
