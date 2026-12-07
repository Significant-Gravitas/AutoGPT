import { Text } from "@/components/atoms/Text/Text";

interface Props {
  message: string;
  onRetry: () => void;
}

export function ArtifactLoadError({ message, onRetry }: Props) {
  return (
    <div
      role="alert"
      className="flex flex-col items-center justify-center gap-3 p-8 text-center"
    >
      <Text variant="body" leading="5" as="p" tone="muted">
        Failed to load content
      </Text>
      <Text variant="small" leading="4" as="p" tone="subtle">
        {message}
      </Text>
      <button
        type="button"
        onClick={onRetry}
        className="rounded-md border border-border-base bg-surface px-3 py-1.5 shadow-sm transition-colors hover:bg-surface-muted focus-visible:ring-2 focus-visible:ring-brand/60 focus-visible:outline-none"
      >
        <Text
          as="span"
          variant="small"
          weight="medium"
          leading="4"
          tone="body"
          className="block"
        >
          Try again
        </Text>
      </button>
    </div>
  );
}
