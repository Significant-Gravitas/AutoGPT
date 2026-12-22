import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import {
  UserQuestion01Icon,
  UserSearch01Icon,
} from "@hugeicons/core-free-icons";
import { environment } from "@/services/environment";
import { getSpendingSearchHref } from "../helpers";

export function EmptyState() {
  return (
    <div className="flex flex-col items-center gap-2 py-16 text-center">
      <span className="flex text-foreground-subtle">
        <Icon icon={UserSearch01Icon} size={32} aria-hidden />
      </span>
      <Text variant="large" weight="medium" as="h2">
        Look up a user
      </Text>
      <Text variant="body" tone="secondary">
        Paste a user ID or the complete email address.
      </Text>
    </div>
  );
}

export function NotFoundState({ query }: { query: string }) {
  return (
    <div className="flex flex-col items-center gap-2 py-16 text-center">
      <span className="flex text-foreground-subtle">
        <Icon icon={UserQuestion01Icon} size={32} aria-hidden />
      </span>
      <Text variant="large" weight="medium" as="h2" className="break-all">
        No user matches <span className="font-medium">{query}</span>
      </Text>
      <Text variant="body" tone="secondary">
        Lookup is exact: a full user ID or the complete email address.
      </Text>
      {environment.isCloud() ? (
        <Link
          variant="secondary"
          href={getSpendingSearchHref(query)}
          className="mt-2"
        >
          Search spending history for &ldquo;{query}&rdquo; instead
        </Link>
      ) : null}
    </div>
  );
}

export function LookupSkeleton() {
  return (
    <div
      className="flex flex-col gap-6"
      aria-busy="true"
      aria-live="polite"
      aria-label="Loading user"
    >
      <Skeleton className="h-[88px] w-full rounded-2xl" />
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="flex flex-col gap-6">
          <Skeleton className="h-[220px] w-full rounded-2xl" />
          <Skeleton className="h-[160px] w-full rounded-2xl" />
          <Skeleton className="h-[200px] w-full rounded-2xl" />
          <Skeleton className="h-[180px] w-full rounded-2xl" />
        </div>
        <div className="flex flex-col gap-6">
          <Skeleton className="h-[260px] w-full rounded-2xl" />
          <Skeleton className="h-[112px] w-full rounded-2xl" />
        </div>
      </div>
    </div>
  );
}
