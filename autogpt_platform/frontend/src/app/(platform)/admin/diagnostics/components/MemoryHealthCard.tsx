import type { MemoryHealthResponse } from "@/app/api/__generated__/models/memoryHealthResponse";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  health: MemoryHealthResponse | undefined;
  isLoading: boolean;
  isChecking: boolean;
  isError: boolean;
}

export function MemoryHealthCard({
  health,
  isLoading,
  isChecking,
  isError,
}: Props) {
  if (isLoading && !health) {
    return (
      <div
        data-testid="memory-health"
        className="rounded-lg bg-surface-muted p-4"
      >
        <Text variant="body-sm" tone="muted">
          Checking memory...
        </Text>
      </div>
    );
  }

  if (isError || !health) {
    return (
      <div
        data-testid="memory-health"
        className="rounded-lg bg-warning-surface p-4"
      >
        <Text variant="body-sm" tone="warning" weight="semibold">
          Memory: could not be checked
        </Text>
        <Text variant="body-sm" tone="warning">
          The health check itself failed. Try Refresh.
        </Text>
        <CheckingAgain isChecking={isChecking} />
      </div>
    );
  }

  const problems = health.checks.filter((check) => !check.ok);

  return (
    <div
      data-testid="memory-health"
      className={cn(
        "rounded-lg p-4",
        health.healthy ? "bg-accent-surface" : "bg-error-surface",
      )}
    >
      <Text
        variant="body-sm"
        tone={health.healthy ? "accent" : "error-strong"}
        weight="semibold"
      >
        {health.healthy ? "Memory: healthy" : "Memory: not working"}
      </Text>
      {health.healthy ? (
        <Text variant="body-sm" tone="accent">
          The database, embeddings, and fact extraction all answered.
        </Text>
      ) : (
        <ul className="mt-1 space-y-1">
          {problems.map((check) => (
            <li key={check.name}>
              <Text
                variant="body-sm"
                tone="error-strong"
                as="span"
                weight="medium"
              >
                {check.name}:
              </Text>{" "}
              <Text variant="body-sm" tone="error-strong" as="span">
                {check.message ?? "Not working."}
              </Text>
            </li>
          ))}
        </ul>
      )}
      <CheckingAgain isChecking={isChecking} />
    </div>
  );
}

function CheckingAgain({ isChecking }: { isChecking: boolean }) {
  return (
    <div role="status">
      {isChecking && (
        <Text variant="body-sm" tone="muted">
          Checking again...
        </Text>
      )}
    </div>
  );
}
