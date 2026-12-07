import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import { ComputerIcon } from "@hugeicons/core-free-icons";

interface Props {
  name: string;
}

// What the computer calls itself: its own word, which anyone can put in a
// link to this page. So it stands in a tag of its own, never inside one of
// AutoGPT's sentences, in two lines at most, and kept apart from the text
// around it whichever way its letters run. It is often its owner's name, so
// a session replay does not record it.
export function ComputerName({ name }: Props) {
  return (
    <div
      className={cn(
        "flex max-w-full items-start gap-2 overflow-hidden rounded-lg bg-surface-muted px-3 py-1.5",
        HIDDEN_FROM_REPLAY,
      )}
    >
      <Icon
        icon={ComputerIcon}
        tone="subtle"
        className="mt-0.5 shrink-0"
        aria-hidden="true"
      />
      <Text
        variant="body"
        weight="medium"
        as="span"
        className="line-clamp-2 min-w-0 text-left break-words"
      >
        <bdi title={name}>{name}</bdi>
      </Text>
    </div>
  );
}
