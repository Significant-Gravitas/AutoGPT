import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { computerNameAsShown } from "@/lib/computer-name";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import { ComputerIcon } from "@hugeicons/core-free-icons";

interface Props {
  name: string;
}

// What the computer calls itself: its own word, which anyone can put in a
// link to this page. So it reads as a name and nothing else: in a tag of its
// own, never inside one of AutoGPT's sentences, in quotation marks as the
// approval card writes a computer's name, on one line, cut where an ordinary
// name has ended, and kept apart from the text around it whichever way its
// letters run. It is often its owner's name, so a session replay does not
// record it.
export function ComputerName({ name }: Props) {
  return (
    <div
      className={cn(
        "flex max-w-full items-center gap-2 overflow-hidden rounded-lg bg-surface-muted px-3 py-1.5",
        HIDDEN_FROM_REPLAY,
      )}
    >
      <Icon
        icon={ComputerIcon}
        tone="subtle"
        className="shrink-0"
        aria-hidden="true"
      />
      <Text variant="body" weight="medium" as="span" className="flex min-w-0">
        “<bdi className="min-w-0 truncate">{computerNameAsShown(name)}</bdi>”
      </Text>
    </div>
  );
}
