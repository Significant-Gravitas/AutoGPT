import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

export function OAuthAppListSkeleton() {
  return (
    <div data-testid="oauth-app-list-loading" className="flex flex-col gap-3">
      {[0, 1, 2].map((row) => (
        <Skeleton key={row} className="h-28 w-full rounded-xl" />
      ))}
    </div>
  );
}
