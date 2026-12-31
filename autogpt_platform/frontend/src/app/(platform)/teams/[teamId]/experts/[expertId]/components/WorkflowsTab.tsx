import {
  ArrowRight01Icon,
  WorkflowSquare01Icon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";

import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { getLibraryAgentHref } from "@/services/org-team/builder";

import { TabHeading } from "./TabHeading";

interface Props {
  expert: TeamExpert;
}

/** What the expert can run. */
export function WorkflowsTab({ expert }: Props) {
  const { name, workflows } = expert;
  return (
    <section
      aria-label="Workflows"
      className="flex max-w-[46rem] flex-col gap-2"
    >
      <TabHeading
        title="Workflows"
        count={workflows.length}
        line={`What ${name} can run`}
      />
      {workflows.length === 0 ? (
        <div className="rounded-2xl bg-surface p-8 text-center smooth-shadow-ring-sm">
          <Text variant="body" tone="secondary">
            No workflows yet
          </Text>
        </div>
      ) : (
        <ul className="divide-y divide-separator overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm">
          {workflows.map((workflow) => (
            <li key={workflow.id}>
              <WorkflowRow expert={expert} workflow={workflow} />
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

interface RowProps {
  expert: TeamExpert;
  workflow: ExpertWorkflowRef;
}

function WorkflowRow({ expert, workflow }: RowProps) {
  const row = (
    <>
      <Icon
        icon={WorkflowSquare01Icon}
        size={18}
        tone="muted"
        className="shrink-0"
      />
      <Text
        as="span"
        variant="body"
        weight="medium"
        tone="primary"
        className="min-w-0 truncate"
      >
        {workflow.name ?? "Unnamed workflow"}
      </Text>
    </>
  );
  // One from the Marketplace has no page its members can open yet.
  if (workflow.store_listing_version_id || !workflow.library_agent_id) {
    return (
      <div className="flex min-h-12 items-center gap-3 px-4 py-2.5">{row}</div>
    );
  }
  return (
    <Link
      // It is the team's, whichever team the person works in.
      href={getLibraryAgentHref(
        workflow.library_agent_id,
        expert.organization_id,
        expert.team_id,
      )}
      className="flex min-h-12 items-center gap-3 px-4 py-2.5 transition-colors outline-none hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-inset"
    >
      {row}
      <Icon
        icon={ArrowRight01Icon}
        size={16}
        tone="muted"
        className="ml-auto shrink-0"
      />
    </Link>
  );
}
