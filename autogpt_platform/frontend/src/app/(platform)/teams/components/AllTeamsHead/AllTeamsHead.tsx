import {
  ArrowRight01Icon,
  WorkflowSquare10Icon,
} from "@hugeicons/core-free-icons";
import NextLink from "next/link";
import type { ReactNode } from "react";

import { COMPANY_WIDE_TAB, TAB_PARAM } from "@/app/(platform)/library/types";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import { CompanyAbout } from "@/components/contextual/CompanyAbout/CompanyAbout";

interface Props {
  orgName: string;
  avatarUrl: string | null;
  facts: string[];
  about: string | null;
  // The button of someone who can make a team.
  action: ReactNode;
}

/** The organization itself, over its teams. */
export function AllTeamsHead({
  orgName,
  avatarUrl,
  facts,
  about,
  action,
}: Props) {
  return (
    <header className="overflow-hidden rounded-lg border border-separator bg-surface">
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 p-4 md:p-5">
        <div className="flex min-w-0 items-center gap-3">
          <OrgTile name={orgName} avatarUrl={avatarUrl} size="large" />
          <div className="flex min-w-0 flex-col">
            <Text variant="h3" as="h1" className="break-words">
              <bdi>{orgName}</bdi>
            </Text>
            {facts.length ? (
              <Text variant="small" tone="secondary">
                {facts.join(" · ")}
              </Text>
            ) : null}
          </div>
        </div>
        {/* On a phone "New team" comes last, under what is written here. */}
        {about ? (
          <div className="basis-full md:order-last">
            <CompanyAbout orgName={orgName} about={about} />
          </div>
        ) : null}
        {action}
      </div>
      <CompanyWide orgName={orgName} />
    </header>
  );
}

const COMPANY_WIDE_HREF = `/library?${TAB_PARAM}=${COMPANY_WIDE_TAB}`;

/** The workflows no team has. On a phone the whole band opens them. */
function CompanyWide({ orgName }: { orgName: string }) {
  return (
    <div className="relative flex items-center gap-3 border-t border-separator bg-surface-muted p-4 md:gap-6 md:px-5">
      <div className="flex min-w-0 flex-1 items-start gap-3">
        <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-surface text-foreground-secondary">
          <Icon icon={WorkflowSquare10Icon} size={16} />
        </span>
        <div className="flex min-w-0 flex-col">
          <Text variant="body" weight="medium" as="h2">
            Company-wide
          </Text>
          <Text variant="small" tone="secondary">
            Workflows that belong to all of {orgName}, not to one team. Anyone
            here can run and change them.
          </Text>
        </div>
      </div>
      <NextLink
        href={COMPANY_WIDE_HREF}
        aria-label="Open company-wide workflows"
        className="shrink-0 rounded-sm after:absolute after:inset-0 focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none md:hidden"
      >
        <Icon icon={ArrowRight01Icon} size={16} tone="subtle" />
      </NextLink>
      <Button
        as="NextLink"
        href={COMPANY_WIDE_HREF}
        variant="secondary"
        size="small"
        className="shrink-0 max-md:hidden"
      >
        Open
      </Button>
    </div>
  );
}
