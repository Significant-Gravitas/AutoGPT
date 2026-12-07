import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

export function RunDetailSkeleton() {
  return (
    <div className="flex flex-col gap-3">
      <Skeleton className="h-24 w-full rounded-2xl" />
      <Skeleton className="h-40 w-full rounded-2xl" />
    </div>
  );
}
