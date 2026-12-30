import { ArrowRight01Icon } from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { PersonInitials } from "../../../../components/PersonInitials/PersonInitials";
import { personName } from "../../../../people";

interface Props {
  member: { user_id: string; name?: string | null; email: string };
  isYou: boolean;
  detail: string;
  // Opens the member, for people who can change them.
  onOpen?: () => void;
}

const ROW_CLASS =
  "flex min-h-14 w-full items-center gap-3 px-4 py-2.5 text-left";

export function MemberRow({ member, isYou, detail, onOpen }: Props) {
  const content = (
    <>
      <PersonInitials person={member} />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text as="span" variant="body" weight="medium" className="truncate">
          {personName(member)}
          {isYou ? " (you)" : ""}
        </Text>
        <Text as="span" variant="small" tone="muted">
          {detail}
        </Text>
      </span>
    </>
  );

  return (
    <li data-testid="team-member-row">
      {onOpen ? (
        <button
          type="button"
          onClick={onOpen}
          className={`${ROW_CLASS} transition-colors duration-fast hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:outline-none`}
        >
          {content}
          <Icon
            icon={ArrowRight01Icon}
            size={16}
            tone="muted"
            className="shrink-0"
          />
        </button>
      ) : (
        <div className={ROW_CLASS}>{content}</div>
      )}
    </li>
  );
}
