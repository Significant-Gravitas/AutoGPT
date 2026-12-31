import { PlayIcon } from "@hugeicons/core-free-icons";
import NextLink from "next/link";
import type { ReactNode } from "react";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { GrantCapability } from "@/services/org-team/grants";
import { getBuilderHref } from "@/services/org-team/builder";
import { useOrgWork } from "@/services/org-team/useOrgWork";

interface Props {
  grant: ReceivedGrantResponse;
  organizationId: string | null;
  /** The square of the team its line names first, if it names one. */
  mark: ReactNode;
  /** Whose it is, who shared it and since when. */
  line: ReactNode;
}

/** A workflow somebody shared with a team. */
export function SharedWorkflowRow({
  grant,
  organizationId,
  mark,
  line,
}: Props) {
  const { offReason } = useOrgWork(organizationId);
  const name = grant.graph_name || "Shared workflow";
  // One that starts by itself has nothing to press.
  const canRun =
    grant.capability === GrantCapability.Execute && !grant.has_external_trigger;
  const lookInside = `Look inside ${name}`;
  const place = {
    graphId: grant.agent_graph_id,
    // A share that gets every change opens whichever version is active now;
    // the one it stores is the one first shared.
    graphVersion: grant.follow_latest ? null : grant.agent_graph_version,
    organizationId,
    teamId: grant.principal_id,
  };
  const href = getBuilderHref(place);
  const runHref = getBuilderHref({ ...place, opensRunDialog: true });

  return (
    <li
      className="relative flex flex-col gap-1.5 px-4 py-3.5 max-md:hover:bg-surface-muted"
      data-testid="shared-with-teams-row"
    >
      <div className="flex items-center gap-3">
        <div className="min-w-0 flex-1">
          <Text variant="body" weight="medium" className="break-words">
            <bdi>{name}</bdi>
          </Text>
          {grant.graph_description ? (
            <Text
              variant="small"
              tone="muted"
              title={grant.graph_description}
              className="truncate"
            >
              {grant.graph_description}
            </Text>
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {canRun ? (
            <>
              {/* On a phone the row itself opens it, under the button. */}
              <NextLink
                href={href}
                aria-label={lookInside}
                className="absolute inset-0 focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none focus-visible:ring-inset md:hidden"
              />
              <Button
                as="NextLink"
                href={href}
                variant="ghost"
                size="small"
                aria-label={lookInside}
                className="max-md:hidden"
              >
                Look inside
              </Button>
              {offReason ? (
                <div className="relative">
                  <ReadOnlyReasonTooltip reason={offReason}>
                    <Button
                      size="small"
                      leadingIcon={PlayIcon}
                      aria-label={`Run ${name}`}
                      disabled
                    >
                      Run
                    </Button>
                  </ReadOnlyReasonTooltip>
                </div>
              ) : (
                <Button
                  as="NextLink"
                  href={runHref}
                  size="small"
                  leadingIcon={PlayIcon}
                  aria-label={`Run ${name}`}
                  className="relative"
                >
                  Run
                </Button>
              )}
            </>
          ) : (
            <Button
              as="NextLink"
              href={href}
              variant="secondary"
              size="small"
              aria-label={lookInside}
              className="max-md:after:absolute max-md:after:inset-0"
            >
              Look inside
            </Button>
          )}
        </div>
      </div>
      <div className="flex items-center gap-1.5">
        {mark}
        <Text variant="small" tone="secondary" className="min-w-0 break-words">
          {line}
        </Text>
      </div>
    </li>
  );
}
