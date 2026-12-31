import {
  Chair01Icon,
  Mail01Icon,
  UserAdd01Icon,
} from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { INVITATION_DAYS } from "@/services/org-team/invitation-words";

interface Props {
  countsSeats: boolean;
  onInvite: () => void;
}

export function AloneCard({ countsSeats, onInvite }: Props) {
  return (
    <div className="flex flex-col items-center gap-6 rounded-2xl border border-border-base bg-surface px-6 py-8 text-center shadow-sm">
      <div aria-hidden className="flex items-end">
        <span className="-mr-7 flex h-20 w-16 -rotate-12 items-center justify-center rounded-xl border border-border-base bg-surface text-sky shadow-sm">
          <Icon icon={Mail01Icon} size={20} />
        </span>
        <span className="z-raised mb-3 flex h-20 w-16 items-center justify-center rounded-xl border border-border-base bg-surface shadow-md">
          <Icon icon={UserAdd01Icon} size={22} tone="brand" />
        </span>
        <span className="-ml-7 flex h-20 w-16 rotate-12 items-center justify-center rounded-xl border border-border-base bg-surface text-orange shadow-sm">
          <Icon icon={Chair01Icon} size={20} />
        </span>
      </div>
      <div className="flex max-w-72 flex-col gap-1">
        <Text variant="large" as="h3" weight="medium">
          It&apos;s just you so far
        </Text>
        <Text variant="body" tone="muted">
          Invite the people you work with.
          {countsSeats
            ? ` Each invitation holds a seat for ${INVITATION_DAYS} days.`
            : null}
        </Text>
      </div>
      <Button
        variant="secondary"
        size="small"
        leadingIcon={UserAdd01Icon}
        onClick={onInvite}
      >
        Invite
      </Button>
    </div>
  );
}
