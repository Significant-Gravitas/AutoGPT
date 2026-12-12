import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import type { HomeTaskExpertView } from "../../types";

interface Props {
  expert: HomeTaskExpertView;
  size?: number;
  /** Sits at the right end of the row: a tag, the phone's step dots. */
  end?: ReactNode;
}

export function ExpertFace({
  expert,
  size = 44,
}: {
  expert: HomeTaskExpertView;
  size?: number;
}) {
  if (expert.id === null) return <AutopilotAvatar size={size} />;
  return (
    <ExpertAvatar name={expert.name} avatarUrl={expert.avatarUrl} size={size} />
  );
}

/** The Expert's face, name and role at the top of a card. */
export function ExpertByline({ expert, size = 44, end }: Props) {
  return (
    <div className="flex min-w-0 items-center gap-3">
      <ExpertFace expert={expert} size={size} />
      <div className="min-w-0 flex-1">
        <Text
          variant="body-md"
          weight="medium"
          tone="primary"
          className="break-words"
        >
          {expert.name}
        </Text>
        <Text variant="body-sm" tone="secondary" className="break-words">
          {expert.role}
        </Text>
      </div>
      {end}
    </div>
  );
}
