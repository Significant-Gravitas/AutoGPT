import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { ROWS_AT_A_TIME } from "../helpers";
import { COLUMNS } from "./columns";

export function ListHeader({ columns }: { columns: string[] }) {
  return (
    <div
      className={cn(
        "hidden gap-4 border-b border-separator px-4 py-2.5 md:grid",
        COLUMNS,
      )}
    >
      {columns.map((column) => (
        <Text key={column} variant="small" as="span" tone="muted">
          {column}
        </Text>
      ))}
    </div>
  );
}

export function LoadingRows() {
  return [0, 1, 2].map((row) => (
    <li
      key={row}
      aria-hidden="true"
      className="flex items-center gap-3 px-4 py-3"
    >
      <Skeleton className="size-10 shrink-0 rounded-md" />
      <span className="flex flex-1 flex-col gap-2">
        <Skeleton className="h-4 w-40" />
        <Skeleton className="h-3 w-64 max-w-full" />
      </span>
    </li>
  ));
}

interface FailedRowProps {
  children: string;
  onRetry: () => void;
}

export function FailedRow({ children, onRetry }: FailedRowProps) {
  return (
    <li className="flex items-center justify-between gap-3 px-4 py-3">
      <Text variant="body" tone="secondary">
        {children}
      </Text>
      <Button
        variant="secondary"
        size="small"
        onClick={onRetry}
        className="shrink-0"
      >
        Retry
      </Button>
    </li>
  );
}

interface MoreRowProps {
  hidden: number;
  onMore: () => void;
}

export function MoreRow({ hidden, onMore }: MoreRowProps) {
  if (hidden <= 0) return null;
  return (
    <li className="px-4 py-3">
      <Button variant="link" size="inline" onClick={onMore}>
        {`Show ${Math.min(hidden, ROWS_AT_A_TIME)} more`}
      </Button>
    </li>
  );
}
