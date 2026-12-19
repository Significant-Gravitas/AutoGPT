import type { MemoryHealthResponse } from "@/app/api/__generated__/models/memoryHealthResponse";
import { cn } from "@/lib/utils";

interface Props {
  health: MemoryHealthResponse | undefined;
  isLoading: boolean;
  isError: boolean;
}

export function MemoryHealthCard({ health, isLoading, isError }: Props) {
  if (isLoading && !health) {
    return (
      <div
        data-testid="memory-health"
        className="rounded-lg bg-muted p-4 text-foreground-tertiary"
      >
        Checking memory...
      </div>
    );
  }

  if (isError || !health) {
    return (
      <div
        data-testid="memory-health"
        className="rounded-lg bg-warning-surface p-4 text-yellow-foreground"
      >
        <p className="font-semibold">Memory: could not be checked</p>
        <p className="text-sm">The health check itself failed. Try Refresh.</p>
      </div>
    );
  }

  const problems = health.checks.filter((check) => !check.ok);

  return (
    <div
      data-testid="memory-health"
      className={cn(
        "rounded-lg p-4",
        health.healthy
          ? "bg-accent-surface text-accent-strong"
          : "bg-error-surface text-error-foreground",
      )}
    >
      <p className="font-semibold">
        {health.healthy ? "Memory: healthy" : "Memory: not working"}
      </p>
      {health.healthy ? (
        <p className="text-sm">
          The database, embeddings and fact extraction all answered.
        </p>
      ) : (
        <ul className="mt-1 space-y-1 text-sm">
          {problems.map((check) => (
            <li key={check.name}>
              <span className="font-medium">{check.name}:</span>{" "}
              {check.message ?? "Not working."}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
