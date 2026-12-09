"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import dynamic from "next/dynamic";

const RaiseFlow = dynamic(
  () =>
    import("./components/RaiseFlow/RaiseFlow").then(
      (module) => module.RaiseFlow,
    ),
  { ssr: false, loading: RaiseSkeleton },
);

export default function RaisePage() {
  const { user } = useAuth();
  // A saved draft is only restored for the account that wrote it, so the
  // flow waits to know who is signed in, and starts over for another one.
  if (!user) return <RaiseSkeleton />;
  return <RaiseFlow key={user.id} userId={user.id} />;
}

function RaiseSkeleton() {
  return (
    <main
      className="min-h-screen bg-canvas lg:h-screen lg:overflow-hidden"
      aria-label="Loading…"
    >
      <div className="grid w-full items-stretch lg:h-full lg:grid-cols-2">
        <div className="order-2 flex flex-col gap-4 px-4 pt-6 pb-16 sm:px-6 lg:order-1 lg:h-screen lg:overflow-y-auto lg:px-8">
          <Skeleton className="h-16 w-3/4 rounded-3xl" />
          <Skeleton className="h-40 w-full rounded-2xl" />
        </div>
        <div className="order-1 m-2 overflow-hidden rounded-5xl bg-surface-hover/40 p-4 sm:p-6 lg:order-2">
          <Skeleton className="h-80 w-full rounded-4xl" />
        </div>
      </div>
    </main>
  );
}
