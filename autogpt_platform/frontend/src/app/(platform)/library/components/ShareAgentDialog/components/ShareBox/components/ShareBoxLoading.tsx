import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import { BoxLabel } from "./BoxLabel";

const ROW = (
  <li className="flex min-h-14 items-center gap-3 py-2">
    <Skeleton className="size-6 shrink-0 rounded-md" />
    <div className="flex flex-1 flex-col gap-1.5">
      <Skeleton className="h-3.5 w-24 rounded" />
      <Skeleton className="h-3 w-40 rounded" />
    </div>
  </li>
);

export function ShareBoxLoading() {
  return (
    <div
      className="flex flex-col gap-5"
      data-testid="share-box-loading"
      aria-busy
    >
      <div className="flex flex-col gap-1">
        <BoxLabel>Shared with</BoxLabel>
        <ul className="flex flex-col divide-y divide-separator">
          {ROW}
          {ROW}
        </ul>
      </div>
      <div className="flex flex-col gap-2">
        <BoxLabel>Add a team</BoxLabel>
        <div className="flex flex-wrap gap-2">
          <Skeleton className="h-10 w-28 rounded-pill" />
          <Skeleton className="h-10 w-32 rounded-pill" />
          <Skeleton className="h-10 w-28 rounded-pill" />
        </div>
      </div>
    </div>
  );
}
