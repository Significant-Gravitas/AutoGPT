import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import { ExpertAvatar } from "../../../ChatMessagesContainer/components/ExpertAvatar/ExpertAvatar";
import { ownerLine, personName, type ExpertTaskPerson } from "../../helpers";

interface Props {
  titleId: string;
  title: string;
  expert: ExpertTaskPerson | null;
  /** The status mark, at the header's end. */
  status?: ReactNode;
  actions?: ReactNode;
}

/** The face of whoever has the task, the title, "Max, Sales Development
 *  Rep", and where it stands. */
export function TaskHeader({ titleId, title, expert, status, actions }: Props) {
  return (
    <div className="flex items-start gap-3">
      <ExpertAvatar
        name={personName(expert)}
        avatarUrl={expert?.avatarUrl ?? null}
        color={expert?.color}
        isAutopilot={!expert}
      />
      <div className="min-w-0 flex-1 pt-px">
        <Text
          as="h3"
          id={titleId}
          variant="body-md"
          weight="medium"
          tone="primary"
          className="break-words"
        >
          {title}
        </Text>
        <Text variant="body-sm" tone="secondary" className="break-words">
          {ownerLine(expert)}
        </Text>
      </div>
      {status || actions ? (
        <div className="flex h-9 shrink-0 items-center gap-1">
          {status}
          {actions}
        </div>
      ) : null}
    </div>
  );
}
