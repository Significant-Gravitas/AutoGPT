import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { File01Icon } from "@hugeicons/core-free-icons";
import type { ExpertTaskFile, ExpertTaskResult } from "../../helpers";
import { ResultPreview } from "./ResultPreview";

interface Props {
  result: ExpertTaskResult;
  onOpenFile?: (fileId: string) => void;
}

export function TaskResult({ result, onOpenFile }: Props) {
  const files = result.files ?? [];
  return (
    <section
      aria-label="Result"
      data-testid="expert-task-result"
      className="flex flex-col gap-2.5"
    >
      <div>
        <Text variant="body-sm" weight="medium" tone="muted">
          Result
        </Text>
        <Text variant="body-md" tone="primary" className="mt-1 break-words">
          {result.summary}
        </Text>
      </div>
      {files.map((file) => (
        <FileRow key={file.id} file={file} onOpen={onOpenFile} />
      ))}
      {result.preview && result.preview.rows.length > 0 ? (
        <ResultPreview preview={result.preview} />
      ) : null}
    </section>
  );
}

interface FileRowProps {
  file: ExpertTaskFile;
  onOpen?: (fileId: string) => void;
}

function FileRow({ file, onOpen }: FileRowProps) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-border-base px-3 py-2.5">
      <Icon icon={File01Icon} size={20} tone="subtle" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <Text
          variant="body"
          weight="medium"
          tone="primary"
          className="truncate"
        >
          {file.name}
        </Text>
        <Text variant="small" tone="muted">
          Saved to Files
        </Text>
      </div>
      {onOpen ? (
        <Button
          variant="secondary"
          size="small"
          className="min-w-0 shrink-0"
          aria-label={`Open ${file.name}`}
          onClick={() => onOpen(file.id)}
        >
          Open
        </Button>
      ) : null}
    </div>
  );
}
