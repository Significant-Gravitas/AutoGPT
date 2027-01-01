import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { Tick02Icon } from "@hugeicons/core-free-icons";
import { type ReactNode, useEffect, useId, useRef } from "react";

interface Props {
  number: number;
  title: string;
  state: "to-do" | "open" | "done";
  /** What was settled, for a step that is done. */
  summary?: string;
  onChange: () => void;
  disabled?: boolean;
  /** When it opens in place of another step, whose button is gone. */
  takesFocus: boolean;
  children: ReactNode;
}

export function StepCard({
  number,
  title,
  state,
  summary,
  onChange,
  disabled,
  takesFocus,
  children,
}: Props) {
  const titleID = useId();
  const openRef = useRef<HTMLElement>(null);
  const isOpen = state === "open";

  useEffect(() => {
    if (isOpen && takesFocus) openRef.current?.focus();
  }, [isOpen, takesFocus]);

  if (state === "done") {
    return (
      <section
        aria-labelledby={titleID}
        className="flex items-start gap-3 rounded-2xl border border-border-base px-4 py-3"
      >
        <span
          aria-hidden="true"
          className="mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-full bg-action text-action-foreground"
        >
          <Icon icon={Tick02Icon} size={14} />
        </span>
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <Text variant="body" weight="medium" as="h3" id={titleID}>
            {title}
          </Text>
          <Text variant="small" tone="secondary" className="break-words">
            {summary}
          </Text>
        </div>
        <Button
          type="button"
          variant="link"
          size="inline"
          aria-label={`Change ${title}`}
          disabled={disabled}
          onClick={onChange}
          className="shrink-0"
        >
          Change
        </Button>
      </section>
    );
  }

  return (
    <section
      ref={openRef}
      tabIndex={-1}
      aria-labelledby={titleID}
      className={cn(
        "flex flex-col gap-3 rounded-2xl border border-border-base px-4 focus:outline-none",
        isOpen ? "py-4" : "py-3",
      )}
    >
      <div className="flex items-center gap-3">
        <span
          aria-hidden="true"
          className={cn(
            "flex size-6 shrink-0 items-center justify-center rounded-full border text-caption",
            isOpen
              ? "border-action font-medium text-foreground-base"
              : "border-border-strong text-foreground-tertiary",
          )}
        >
          {number}
        </span>
        <Text
          variant="body"
          weight="medium"
          as="h3"
          id={titleID}
          tone={isOpen ? undefined : "muted"}
        >
          {title}
        </Text>
      </div>
      {isOpen ? children : null}
    </section>
  );
}
