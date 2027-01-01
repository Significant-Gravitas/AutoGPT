import type { ReactNode } from "react";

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
    </header>
  );
}
