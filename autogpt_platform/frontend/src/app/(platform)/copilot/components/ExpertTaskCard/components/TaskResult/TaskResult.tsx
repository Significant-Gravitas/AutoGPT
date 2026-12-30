import type { ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { MAX_RESULT_POINTS, type ExpertTaskResult } from "../../helpers";
import { FileRow } from "../FileRow/FileRow";
import { ResultPoints } from "../ResultPoints/ResultPoints";

interface Props {
  result: ExpertTaskResult;
  onOpenFile?: (fileId: string) => void;
  /** Under the lead, before the points: what the answers came to. */
  children?: ReactNode;
}

/** A finished task's result, as Home's result card has it: the sentence it
 *  leads with, what the answers came to, up to three points and the files,
 *  as quiet muted rows. */
export function TaskResult({ result, onOpenFile, children }: Props) {
  const points = (result.points ?? []).slice(0, MAX_RESULT_POINTS);
  const files = result.files ?? [];
  return (
    <section
      aria-label="Result"
      data-testid="expert-task-result"
      className="flex flex-col gap-2.5"
    >
      {result.lead ? (
        <Text
          data-testid="expert-task-result-lead"
          variant="body-md"
          weight="medium"
          tone="primary"
          className="text-pretty break-words"
        >
          {result.lead}
        </Text>
      ) : null}
      {children}
      {points.length ? <ResultPoints points={points} /> : null}
      {files.length ? (
        <ul aria-label="Files" className="flex flex-col gap-2">
          {files.map((file) => (
            <FileRow
              key={file.id}
              file={file}
              onOpen={onOpenFile ? () => onOpenFile(file.id) : undefined}
            />
          ))}
        </ul>
      ) : null}
    </section>
  );
}
