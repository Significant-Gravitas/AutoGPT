import type { ReactNode } from "react";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

export function MembersSkeleton() {
  return (
    <div
      role="status"
      aria-label="Loading members"
      className="flex flex-col gap-5"
    >
      <div className="flex flex-col gap-2">
        <Skeleton className="h-7 w-52" />
        <Skeleton className="h-4 w-64" />
      </div>
      <div className="flex flex-col divide-y divide-separator">
        <SkeletonRow>
          <Skeleton className="h-4 w-36" />
        </SkeletonRow>
        <SkeletonRow>
          <Skeleton className="h-4 w-44" />
        </SkeletonRow>
        <SkeletonRow>
          <Skeleton className="h-4 w-32" />
        </SkeletonRow>
        <SkeletonRow>
          <Skeleton className="h-4 w-40" />
        </SkeletonRow>
        <SkeletonRow>
          <Skeleton className="h-4 w-28" />
        </SkeletonRow>
      </div>
    </div>
  );
}

function SkeletonRow({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-center gap-3 py-2.5">
      <Skeleton className="size-8 rounded-full" />
      {children}
    </div>
  );
}
