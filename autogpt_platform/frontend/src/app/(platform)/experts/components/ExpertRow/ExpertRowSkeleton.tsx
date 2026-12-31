import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

export function ExpertRowSkeleton() {
  return (
    <li aria-hidden className="flex items-center gap-3 p-3">
      <Skeleton className="size-12 shrink-0 rounded-xl" />
      <span className="flex flex-1 flex-col gap-2">
        <Skeleton className="h-3.5 w-24 rounded-pill" />
        <Skeleton className="h-3 w-40 rounded-pill" />
      </span>
      <Skeleton className="size-8 shrink-0 rounded-full" />
    </li>
  );
}
