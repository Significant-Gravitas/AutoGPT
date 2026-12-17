import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

/** Home's tasks while they load, in the shape of the heading, one card and
 *  the team row. */
export function HomeTasksSkeleton() {
  return (
    <div aria-busy="true" aria-label="Loading your tasks" role="status">
      <span className="sr-only">Loading your tasks</span>
      <div className="mb-3.5 flex flex-col gap-2 px-0.5">
        <Skeleton motion="still" className="h-6 w-48" />
        <Skeleton motion="still" className="h-4 w-80 max-w-full" />
      </div>
      <div className="mb-7 overflow-hidden rounded-3xl bg-surface smooth-shadow-ring-sm @min-[580px]:grid @min-[580px]:grid-cols-2">
        <div className="flex flex-col gap-3 p-6">
          <div className="flex items-center gap-3">
            <Skeleton motion="still" className="size-11 rounded-full" />
            <div className="flex flex-col gap-1.5">
              <Skeleton motion="still" className="h-4 w-24" />
              <Skeleton motion="still" className="h-3 w-32" />
            </div>
          </div>
          <Skeleton motion="still" className="mt-2 h-6 w-4/5" />
          <Skeleton motion="still" className="h-6 w-40 rounded-pill" />
          <Skeleton motion="still" className="h-24 w-full rounded-2xl" />
          <Skeleton motion="still" className="mt-2 h-11 w-full rounded-pill" />
        </div>
        <div className="hidden flex-col gap-3 border-l border-separator bg-surface-muted p-6 @min-[580px]:flex">
          <Skeleton motion="still" variant="nested" className="h-4 w-40" />
          <Skeleton motion="still" variant="nested" className="h-4 w-4/5" />
          <Skeleton motion="still" variant="nested" className="h-4 w-3/5" />
          <Skeleton motion="still" variant="nested" className="h-4 w-2/3" />
        </div>
      </div>
      <Skeleton motion="still" className="mb-3 h-5 w-56" />
      {/* Four cells are wider than a phone's column: the rest is cut, as
          the team row's own cells scroll, never the page. */}
      <div className="flex gap-4 overflow-hidden">
        {Array.from({ length: 4 }, (_, index) => (
          <div key={index} className="flex w-24 flex-col gap-2">
            <Skeleton motion="still" className="size-11 rounded-full" />
            <Skeleton motion="still" className="h-3.5 w-16" />
            <Skeleton motion="still" className="h-3 w-20" />
          </div>
        ))}
      </div>
    </div>
  );
}
