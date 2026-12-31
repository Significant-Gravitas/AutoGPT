import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { type ReactNode, useState } from "react";

interface Props {
  title: string;
  hint?: string;
  children?: ReactNode;
}

export function BannerShell({ title, hint, children }: Props) {
  const [isDismissed, setIsDismissed] = useState(false);

  if (isDismissed) return null;

  return (
    <div
      data-id="read-only-banner"
      role="status"
      aria-live="polite"
      className="absolute top-4 left-1/2 z-sticky flex w-max max-w-[calc(100vw-2rem)] -translate-x-1/2 flex-wrap items-center justify-center gap-3 rounded-3xl bg-surface px-4 py-2 shadow-lg select-none sm:flex-nowrap sm:rounded-pill"
    >
      <div className="max-w-[calc(100%-4rem)] px-2 sm:max-w-none">
        <Text variant="body" tone="body">
          {title}
          {hint ? (
            <>
              <br />
              {hint}
            </>
          ) : null}
        </Text>
      </div>
      {children}
      <Button
        variant="ghost"
        size="icon"
        onClick={() => setIsDismissed(true)}
        aria-label="Dismiss"
        title="Dismiss"
      >
        <Icon icon={Cancel01Icon} className="h-4 w-4" />
      </Button>
    </div>
  );
}
