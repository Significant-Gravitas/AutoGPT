import { File01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  file: { id: string; name: string; meta?: string | null };
  /** Opens the file; a row without it is the name alone. */
  onOpen?: () => void;
}

/** A file the task saved: a quiet muted row with its own "Open", the same
 *  on Home's result card and on the chat's task card. */
export function FileRow({ file, onOpen }: Props) {
  return (
    <li className="flex min-w-0 items-center gap-2.5 rounded-xl bg-surface-muted py-1.5 pr-1.5 pl-3">
      <Icon icon={File01Icon} size={16} tone="muted" aria-hidden />
      <div className="min-w-0 flex-1">
        <Text
          variant="body"
          tone="emphasis"
          className="line-clamp-2 break-words"
        >
          {file.name}
        </Text>
        {file.meta ? (
          <Text variant="small" tone="muted" className="truncate">
            {file.meta}
          </Text>
        ) : null}
      </div>
      {onOpen ? (
        <Button
          variant="secondary"
          size="row"
          aria-label={`Open ${file.name}`}
          onClick={onOpen}
        >
          Open
        </Button>
      ) : null}
    </li>
  );
}
