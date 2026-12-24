"use client";

import {
  BookOpenIcon,
  ClockIcon,
  FileIcon,
  FolderIcon,
  ImageIcon,
  LinkSquare01Icon,
  RepeatIcon,
} from "@hugeicons/core-free-icons";
import Link from "next/link";
import { Icon } from "@/components/atoms/Icon/Icon";
import { CARD, HALF, RESULT_GRID } from "./ResultCards";
import {
  formatBytes,
  formatWhen,
  inline,
  resultItemKey,
  str,
} from "./resultHelpers";
import { Text } from "@/components/atoms/Text/Text";

interface SchedulesProps {
  schedules: Record<string, unknown>[];
}

interface ScheduleCreatedProps {
  title: string;
  detail?: string | null;
  nextRunTime?: string | null;
  recurring?: boolean;
  href?: string | null;
}

interface FoldersProps {
  folders: Record<string, unknown>[];
}

interface FilesProps {
  files: Record<string, unknown>[];
}

interface ResultsProps {
  results: Record<string, unknown>[];
}

export function FeatureRequestList({ results }: ResultsProps) {
  return (
    <div className={RESULT_GRID}>
      {results.map((request, i) => (
        <div
          key={resultItemKey(request, i)}
          className={CARD + " flex items-start gap-2.5 p-2.5"}
        >
          <div className="min-w-0 flex-1">
            <Text
              variant="body-sm"
              weight="medium"
              leading="inherit"
              tone="emphasis"
              className="truncate"
            >
              {str(request, "title") ?? inline(request)}
            </Text>
            {str(request, "description") && (
              <Text
                variant="small"
                leading="4"
                tone="muted"
                className="truncate"
              >
                {str(request, "description")}
              </Text>
            )}
          </div>
          {str(request, "identifier") && (
            <span className="shrink-0 rounded-pill bg-surface-hover px-2 py-0.5 text-caption-sm leading-inherit text-foreground-tertiary">
              {str(request, "identifier")}
            </span>
          )}
        </div>
      ))}
    </div>
  );
}

export function ScheduleList({ schedules }: SchedulesProps) {
  return (
    <div className={RESULT_GRID}>
      {schedules.map((schedule, i) => {
        const next = str(schedule, "next_run_time");
        const recurring = !!str(schedule, "cron");
        return (
          <div
            key={resultItemKey(schedule, i)}
            className={CARD + " flex items-center gap-2.5 p-2.5"}
          >
            <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
              <Icon icon={ClockIcon} size={15} tone="secondary" />
            </div>
            <div className="min-w-0 flex-1">
              <Text
                variant="body-sm"
                weight="medium"
                leading="inherit"
                tone="emphasis"
                className="truncate"
              >
                {str(schedule, "name", "message") ?? inline(schedule)}
              </Text>
              {next && (
                <p className="flex items-center gap-1 text-caption text-foreground-tertiary">
                  {recurring && <Icon icon={RepeatIcon} size={11} />}
                  {formatWhen(next)}
                </p>
              )}
            </div>
            {str(schedule, "kind") && (
              <span className="shrink-0 rounded-pill bg-surface-hover px-2 py-0.5 text-caption-sm leading-inherit text-foreground-tertiary">
                {str(schedule, "kind") === "copilot_turn" ? "chat" : "workflow"}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function ScheduleCreatedCard({
  title,
  detail,
  nextRunTime,
  recurring,
  href,
}: ScheduleCreatedProps) {
  const when = nextRunTime ? formatWhen(nextRunTime) : null;
  return (
    <div
      data-testid="schedule-card"
      className={`${CARD} ${HALF} flex items-center gap-2.5 p-2.5`}
    >
      <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
        <Icon icon={ClockIcon} size={15} tone="secondary" />
      </div>
      <div className="min-w-0 flex-1">
        <Text
          variant="body-sm"
          weight="medium"
          leading="inherit"
          tone="emphasis"
          className="truncate"
        >
          {title}
        </Text>
        {(detail || when) && (
          <Text
            variant="small"
            tone="muted"
            className="flex items-center gap-1"
          >
            {recurring && <Icon icon={RepeatIcon} size={11} />}
            {detail && <span className="min-w-0 truncate">{detail}</span>}
            {detail && when && <span aria-hidden="true">·</span>}
            {when && <span className="shrink-0">{when}</span>}
          </Text>
        )}
      </div>
      {href && (
        <Link
          href={href}
          aria-label="Open schedule"
          className="shrink-0 rounded-pill p-1 text-foreground-subtle transition-colors hover:bg-surface-hover hover:text-foreground-body"
        >
          <Icon icon={LinkSquare01Icon} size={14} />
        </Link>
      )}
    </div>
  );
}

export function FolderList({ folders }: FoldersProps) {
  return (
    <div className={RESULT_GRID}>
      {folders.map((folder, i) => {
        const count =
          typeof folder.agent_count === "number" ? folder.agent_count : null;
        return (
          <div
            key={resultItemKey(folder, i)}
            className={CARD + " flex items-center gap-2.5 p-2.5"}
          >
            <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
              <Icon icon={FolderIcon} size={15} tone="secondary" />
            </div>
            <Text
              variant="body-sm"
              weight="medium"
              leading="inherit"
              tone="emphasis"
              className="min-w-0 flex-1 truncate"
            >
              {str(folder, "name") ?? inline(folder)}
            </Text>
            {count !== null && (
              <Text
                variant="small"
                leading="4"
                as="span"
                tone="subtle"
                className="shrink-0"
              >
                {count} workflow{count === 1 ? "" : "s"}
              </Text>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function FileList({ files }: FilesProps) {
  return (
    <div className={`${CARD} ${HALF} divide-y divide-separator`}>
      {files.map((file, i) => {
        const mime = str(file, "mime_type") ?? "";
        const size =
          typeof file.size_bytes === "number" ? file.size_bytes : null;
        const fileIcon = mime.startsWith("image/") ? ImageIcon : FileIcon;
        return (
          <div
            key={resultItemKey(file, i)}
            className="flex items-center gap-2.5 px-2.5 py-2"
          >
            <Icon
              icon={fileIcon}
              size={14}
              tone="subtle"
              className="shrink-0"
            />
            <Text
              variant="small"
              mono
              leading="4"
              as="p"
              tone="body"
              className="min-w-0 flex-1 truncate"
            >
              {str(file, "path", "name") ?? inline(file)}
            </Text>
            {size !== null && (
              <Text
                variant="small"
                leading="4"
                as="span"
                tone="subtle"
                className="shrink-0"
              >
                {formatBytes(size)}
              </Text>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function DocsList({ results }: ResultsProps) {
  return (
    <div className={RESULT_GRID}>
      {results.map((doc, i) => {
        const docUrl = str(doc, "doc_url");
        const section = str(doc, "section");
        return (
          <div
            key={resultItemKey(doc, i)}
            className={CARD + " flex items-start gap-2.5 p-2.5"}
          >
            <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
              <Icon icon={BookOpenIcon} size={15} tone="secondary" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <Text
                  variant="body-sm"
                  weight="medium"
                  leading="inherit"
                  tone="emphasis"
                  className="min-w-0 truncate"
                >
                  {str(doc, "title", "path") ?? inline(doc)}
                </Text>
                {section && (
                  <span className="shrink-0 truncate text-caption-sm leading-inherit text-foreground-subtle">
                    {section}
                  </span>
                )}
              </div>
              {str(doc, "snippet") && (
                <Text
                  variant="small"
                  leading="4"
                  tone="muted"
                  className="truncate"
                >
                  {str(doc, "snippet")}
                </Text>
              )}
            </div>
            {docUrl && (
              <Link
                href={docUrl}
                target="_blank"
                rel="noreferrer"
                aria-label="Open doc"
                className="shrink-0 rounded-pill p-1 text-foreground-subtle transition-colors hover:bg-surface-hover hover:text-foreground-body"
              >
                <Icon icon={LinkSquare01Icon} size={14} />
              </Link>
            )}
          </div>
        );
      })}
    </div>
  );
}
