import {
  Alert02Icon,
  ArrowRight01Icon,
  Delete02Icon,
  MoreVerticalIcon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";

import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { getLibraryAgentHref } from "@/services/org-team/builder";

import { getWorkflowName } from "../helpers";

interface Props {
  expert: TeamExpert;
  workflow: ExpertWorkflowRef;
  /** "Needs Webflow", or null. Stands out for who may do something about it. */
  needs: string | null;
  /** Left out for someone who may not. */
  onRemove?: () => void;
}

export function WorkflowRow({ expert, workflow, needs, onRemove }: Props) {
  const name = getWorkflowName(workflow);
  const row = (
    <>
      <Icon
        icon={WorkflowSquare01Icon}
        size={18}
        tone="muted"
        className="shrink-0"
      />
      <span className="flex min-w-0 flex-col">
        <Text
          as="span"
          variant="body"
          weight="medium"
          tone="primary"
          className="truncate"
        >
          {name}
        </Text>
        {needs ? (
          <span className="flex items-start gap-1">
            {onRemove ? (
              <Icon
                icon={Alert02Icon}
                size={14}
                tone="warning-strong"
                className="mt-0.5 shrink-0"
              />
            ) : null}
            <Text
              as="span"
              variant="small"
              weight={onRemove ? "medium" : "normal"}
              tone={onRemove ? "warning-strong" : "secondary"}
            >
              {needs}
            </Text>
          </span>
        ) : null}
      </span>
    </>
  );

  return (
    <li className="flex items-center">
      {/* One from the Marketplace has no page its members can open yet. */}
      {workflow.store_listing_version_id || !workflow.library_agent_id ? (
        <div className="flex min-h-12 min-w-0 flex-1 items-center gap-3 px-4 py-2.5">
          {row}
        </div>
      ) : (
        <Link
          // It is the team's, whichever team the person works in.
          href={getLibraryAgentHref(
            workflow.library_agent_id,
            expert.organization_id,
            expert.team_id,
          )}
          className="flex min-h-12 min-w-0 flex-1 items-center gap-3 px-4 py-2.5 transition-colors outline-none hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-inset"
        >
          {row}
          {onRemove ? null : (
            <Icon
              icon={ArrowRight01Icon}
              size={16}
              tone="muted"
              className="ml-auto shrink-0"
            />
          )}
        </Link>
      )}
      {onRemove ? (
        <div className="shrink-0 pr-3 pl-1">
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                leadingIcon={MoreVerticalIcon}
                aria-label={`${name} actions`}
                withTooltip={false}
              />
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" sideOffset={6}>
              <DropdownMenuItem onSelect={onRemove} tone="error-strong">
                <span className="flex items-center gap-2">
                  <Icon icon={Delete02Icon} size={14} />
                  Remove from {expert.name}
                </span>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      ) : null}
    </li>
  );
}
