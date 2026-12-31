import Link from "next/link";
import type { CSSProperties } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Text } from "@/components/atoms/Text/Text";
import {
  expertPastel,
  getExpertTopicHex,
} from "@/components/molecules/ExpertAvatar/colors";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import { getTeamExpertHref } from "@/services/experts/team-expert-href";

interface Props {
  expert: TeamExpert;
  canChat: boolean;
}

export function TeamExpertRow({ expert, canChat }: Props) {
  const color = getExpertTopicHex({
    avatarUrl: expert.avatar_url,
    categories: expert.categories,
    role: expert.role,
  });
  const title = getExpertTitle(expert.job_title, expert.role);

  return (
    <li aria-label={expert.name}>
      <Link
        href={getTeamExpertHref(expert, "team")}
        aria-label={`View ${expert.name}`}
        className="flex items-center gap-3 p-3"
      >
        <span
          className="flex size-12 shrink-0 items-center justify-center self-start rounded-xl bg-(--wash)"
          style={{ "--wash": expertPastel(color) } as CSSProperties}
        >
          <ExpertAvatar
            name={expert.name}
            avatarUrl={expert.avatar_url}
            backgroundColor={color}
            size={40}
            frame="outline"
          />
        </span>
        <span className="flex min-w-0 flex-1 flex-col">
          <Text
            as="span"
            variant="body"
            weight="medium"
            tone="primary"
            className="truncate"
          >
            {expert.name}
          </Text>
          <span className="flex min-w-0 gap-1">
            {title ? (
              <Text
                as="span"
                variant="small"
                tone="secondary"
                className="truncate"
              >
                {title}
              </Text>
            ) : null}
            {expert.paused_at ? (
              <Text
                as="span"
                variant="small"
                weight="medium"
                tone="warning-strong"
                className="shrink-0"
              >
                {title ? "· " : null}Paused
              </Text>
            ) : null}
          </span>
        </span>
        {canChat ? null : (
          <Text
            as="span"
            variant="small"
            tone="muted"
            align="right"
            className="w-20 shrink-0 sm:w-auto"
          >
            Chat not ready yet
          </Text>
        )}
      </Link>
    </li>
  );
}
