import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

interface Props {
  label: string;
  rows: number;
}

export function RowsSkeleton({ label, rows }: Props) {
  return (
    <div
      role="status"
      aria-label={label}
      className="divide-y divide-separator rounded-2xl bg-surface smooth-shadow-ring-sm"
    >
      {Array.from({ length: rows }, (_, index) => (
        <div key={index} className="flex items-center gap-3 p-3">
          <Skeleton className="size-10 shrink-0 rounded-xl" />
          <div className="flex flex-1 flex-col gap-2">
            <Skeleton className="h-3.5 w-28 rounded-pill" />
            <Skeleton className="h-3 w-44 max-w-full rounded-pill" />
          </div>
        </div>
      ))}
    </div>
  );
}
