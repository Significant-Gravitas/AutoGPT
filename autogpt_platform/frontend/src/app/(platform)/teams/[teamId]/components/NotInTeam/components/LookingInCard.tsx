import { ViewIcon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { teamInSentence } from "../../../../helpers";

interface Props {
  teamName: string;
  orgName: string;
  isOwner: boolean;
  // Whom to ask to be added.
  askFor: string;
}

/** For the organization's owner and admins, in a private team that isn't
 *  theirs. Nobody joins one by themselves. */
export function LookingInCard({ teamName, orgName, isOwner, askFor }: Props) {
  const role = isOwner ? `As ${orgName}'s owner` : `As an admin of ${orgName}`;
  return (
    <section className="flex items-start gap-3 rounded-2xl border border-dashed border-border-strong p-4">
      <Icon
        icon={ViewIcon}
        size={18}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <div className="flex min-w-0 flex-col gap-1">
        <Text variant="body" weight="medium" as="h2">
          Nothing here is yours. You&apos;re looking in.
        </Text>
        <Text variant="small" tone="secondary">
          You&apos;re not a member of {teamInSentence(teamName)}. {role} you can
          see who is in it, add or remove people and change the team.
          Nobody&apos;s chats are shown to you. To join, ask {askFor} to add
          you.
        </Text>
      </div>
    </section>
  );
}
