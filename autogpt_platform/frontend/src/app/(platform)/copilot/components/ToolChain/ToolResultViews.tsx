"use client";

import {
  CheckmarkCircle02Icon,
  CircleIcon,
  FileIcon,
  GlobeIcon,
  ImageIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { OutsidePicturesContext } from "@/providers/known-pictures/known-pictures";
import { useContext, useLayoutEffect, useRef, useState } from "react";
import type { ChainRow } from "./helpers";
import { CARD, HALF } from "./ResultCards";
import {
  answerText,
  asItems,
  asObject,
  displayValue,
  formatBytes,
  isBlankOutput,
  NOTHING_FOUND,
  humanizeKey,
  inline,
  resultItemKey,
  safeHostname,
  str,
} from "./resultHelpers";
import { Text } from "@/components/atoms/Text/Text";

interface SearchResultsProps {
  items: Record<string, unknown>[];
  answer?: string | null;
}

interface RowProps {
  row: ChainRow;
}

interface ItemsProps {
  items: Record<string, unknown>[];
}

interface ValueProps {
  value: unknown;
}

function ResultFavicon({ domain }: { domain: string | null }) {
  const [failed, setFailed] = useState(false);
  const allowOutside = useContext(OutsidePicturesContext);
  if (!domain || failed || !allowOutside) {
    return (
      <Icon icon={GlobeIcon} size={14} tone="subtle" className="shrink-0" />
    );
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element -- an arbitrary site favicon next/image is not configured for
    <img
      src={`https://${encodeURIComponent(domain)}/favicon.ico`}
      alt=""
      width={14}
      height={14}
      className="size-3.5 shrink-0 rounded-sm"
      referrerPolicy="no-referrer"
      onError={() => setFailed(true)}
    />
  );
}

function ClampedAnswer({ answer }: { answer: string }) {
  const textRef = useRef<HTMLParagraphElement>(null);
  const [clamped, setClamped] = useState(false);

  useLayoutEffect(() => {
    const el = textRef.current;
    if (el) setClamped(el.scrollHeight > el.clientHeight + 1);
  }, [answer]);

  return (
    <div className="relative">
      <p
        ref={textRef}
        className="line-clamp-3 px-3 py-2 text-body-sm leading-5 text-foreground-secondary"
      >
        {answer}
      </p>
      {clamped && (
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-6 bg-gradient-to-t from-surface to-transparent" />
      )}
    </div>
  );
}

export function SearchResults({ items, answer }: SearchResultsProps) {
  return (
    <div className={CARD + " divide-y divide-separator"}>
      {answer && <ClampedAnswer answer={answer} />}
      {items.map((item, i) => {
        const url = str(item, "url", "link");
        const domain = url ? safeHostname(url) : null;
        const title = str(item, "title", "snippet") ?? inline(item);
        const citation = typeof item.n === "number" ? item.n : null;
        return (
          <div
            key={citation === null ? resultItemKey(item, i) : `n:${citation}`}
            className="flex items-center gap-2.5 px-3 py-2"
          >
            {citation !== null && (
              <span className="shrink-0 text-caption text-foreground-secondary tabular-nums">
                [{citation}]
              </span>
            )}
            <ResultFavicon domain={domain} />
            {url ? (
              <a
                href={url}
                target="_blank"
                rel="noreferrer"
                className="min-w-0 truncate text-body-sm leading-inherit text-foreground-body hover:text-foreground-strong hover:underline"
              >
                {title}
              </a>
            ) : (
              <p className="min-w-0 truncate text-body-sm leading-inherit text-foreground-body">
                {title}
              </p>
            )}
            {domain && (
              <Text
                variant="small"
                leading="4"
                as="span"
                tone="subtle"
                className="ml-auto shrink-0"
              >
                {domain}
              </Text>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function Terminal({ row }: RowProps) {
  const input = asObject(row.input);
  const output = asObject(row.output);
  const command = input ? str(input, "command") : null;
  const stdout = output ? str(output, "stdout", "stderr") : null;
  const exitCode = output?.exit_code;
  return (
    <div className="rounded-xl bg-surface-inverse-hover p-3 font-mono text-caption-sm leading-4">
      {command && (
        <p className="break-words whitespace-pre-wrap text-foreground-subtle">
          <span className="text-foreground-tertiary select-none">$ </span>
          {command}
        </p>
      )}
      {stdout && (
        <pre className="mt-1.5 scrollbar-none max-h-40 overflow-y-auto break-words whitespace-pre-wrap text-foreground-inverse">
          {stdout}
        </pre>
      )}
      {typeof exitCode === "number" && exitCode !== 0 && (
        <p className="mt-1.5 text-error-inverse">exit {exitCode}</p>
      )}
    </div>
  );
}

export function TodoList({ row }: RowProps) {
  const input = asObject(row.input);
  const todos = input ? asItems(input.todos) : null;
  if (!todos) return <KeyValueList value={row.output} />;
  return (
    <div className={CARD + " flex flex-col gap-1.5 p-3"}>
      {todos.map((todo, i) => {
        const done = todo.status === "completed";
        const active = todo.status === "in_progress";
        return (
          <div
            key={resultItemKey(todo, i)}
            className="flex items-center gap-2 text-body-sm leading-inherit"
          >
            {done ? (
              <Icon
                icon={CheckmarkCircle02Icon}
                size={15}
                tone="success"
                className="shrink-0"
              />
            ) : (
              <Icon
                icon={CircleIcon}
                size={15}
                tone={active ? "brand" : "disabled"}
                className="shrink-0"
              />
            )}
            <span
              className={
                done
                  ? "text-foreground-subtle line-through"
                  : active
                    ? "font-medium text-foreground-emphasis"
                    : "text-foreground-secondary"
              }
            >
              {str(todo, "content", "activeForm") ?? inline(todo)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function FileCard({ row }: RowProps) {
  const input = asObject(row.input);
  const output = asObject(row.output);
  const path =
    (input ? str(input, "file_path", "path", "filename") : null) ??
    (output ? str(output, "path", "name") : null);
  if (!path) return <KeyValueList value={row.output} />;
  const size = output?.size ?? output?.size_bytes;
  const mime = output ? (str(output, "mime_type") ?? "") : "";
  const preview = output ? str(output, "preview", "content_preview") : null;
  const fileIcon = mime.startsWith("image/") ? ImageIcon : FileIcon;
  return (
    <div className={`${CARD} ${HALF} p-2.5`}>
      <div className="flex items-center gap-2.5">
        <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-surface-hover">
          <Icon icon={fileIcon} size={15} tone="secondary" />
        </div>
        <Text
          variant="small"
          mono
          leading="4"
          as="p"
          tone="body"
          className="min-w-0 flex-1 truncate"
        >
          {path}
        </Text>
        {typeof size === "number" && (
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
      {preview && (
        <p className="mt-1.5 line-clamp-2 pl-9 text-caption whitespace-pre-wrap text-foreground-subtle">
          {preview}
        </p>
      )}
    </div>
  );
}

export function OutputList({ items }: ItemsProps) {
  return (
    <div className={`${CARD} ${HALF} divide-y divide-separator`}>
      {items.map((item, i) => (
        <div key={resultItemKey(item, i)} className="p-2.5">
          <p className="text-caption-sm leading-inherit tracking-wide text-foreground-subtle uppercase">
            {str(item, "name", "key", "label") ?? `Output ${i + 1}`}
          </p>
          <p className="mt-0.5 text-body-sm leading-inherit break-words whitespace-pre-wrap text-foreground-emphasis">
            {displayValue(item.value ?? item)}
          </p>
        </div>
      ))}
    </div>
  );
}

export function KeyValueList({ value }: ValueProps) {
  if (isBlankOutput(value)) return <KeyValueList value={NOTHING_FOUND} />;
  const obj = asObject(value);
  if (!obj || Object.keys(obj).length === 0) {
    const { text, cut } = answerText(value);
    const hasText = text.trim() !== "";
    if (!hasText && !cut) return null;
    return (
      <div className={`${CARD} w-full rounded-2xl p-3`}>
        {hasText && (
          <div className="relative">
            <p className="scrollbar-thin max-h-40 scrollbar-thumb-surface-active scrollbar-track-transparent overflow-y-auto text-body-sm leading-relaxed break-words whitespace-pre-wrap text-foreground-secondary">
              {text}
            </p>
            {cut && (
              <div className="pointer-events-none absolute inset-x-0 bottom-0 h-10 bg-gradient-to-t from-surface to-transparent" />
            )}
          </div>
        )}
        {cut && (
          <p className="mt-2 text-caption-sm leading-inherit text-foreground-subtle">
            Preview of {cut.totalChars.toLocaleString()} characters
            {cut.savedToWorkspace && " — full output saved to the workspace"}
          </p>
        )}
      </div>
    );
  }
  const entries = Object.entries(obj).filter(
    ([, entryValue]) => entryValue !== null && entryValue !== undefined,
  );
  if (entries.length === 0) return <KeyValueList value={NOTHING_FOUND} />;
  return (
    <div className={`${CARD} ${HALF} p-2.5`}>
      {entries.map(([key, entryValue]) => (
        <div
          key={key}
          className="flex items-baseline gap-3 py-1 text-caption first:pt-0 last:pb-0"
        >
          <span className="shrink-0 text-foreground-subtle">
            {humanizeKey(key)}
          </span>
          <span className="ml-auto min-w-0 text-right font-medium break-words text-foreground-body">
            {displayValue(entryValue)}
          </span>
        </div>
      ))}
    </div>
  );
}
