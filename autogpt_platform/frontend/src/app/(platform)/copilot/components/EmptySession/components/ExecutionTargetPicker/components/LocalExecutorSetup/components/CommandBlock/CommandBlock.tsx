import { cn } from "@/lib/utils";

interface Props {
  command: string;
  className?: string;
}

export function CommandBlock({ command, className }: Props) {
  return (
    <pre
      className={cn(
        "max-w-full overflow-x-auto rounded-lg bg-surface-inverse-hover px-3 py-2 text-left font-mono text-caption text-foreground-inverse",
        className,
      )}
    >
      <code translate="no">{command}</code>
    </pre>
  );
}
