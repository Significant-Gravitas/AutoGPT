import { ArrowDown01Icon, RepeatIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { RowIcon } from "@/app/(platform)/copilot/components/ToolChain/RowIcon";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import type { RunViewState } from "../useRunView";
import { LoadFailure } from "./LoadFailure";

interface Props {
  view: RunViewState;
  expertName: string;
}

/** What the expert did, one line each, from what it was told on. */
export function RunSteps({ view, expertName }: Props) {
  const { instructions, steps, hasEarlier } = view;
  if (!instructions && steps.length === 0 && !hasEarlier) return null;
  return (
    <section className="flex flex-col gap-2">
      <Text as="h3" variant="body" weight="medium" tone="primary">
        What {expertName} did
      </Text>
      {view.isEarlierError ? (
        <LoadFailure
          isRetrying={view.isLoadingEarlier}
          onRetry={view.showEarlier}
        >
          Couldn&apos;t load the earlier steps.
        </LoadFailure>
      ) : hasEarlier ? (
        <Button
          variant="link"
          size="inline-xs"
          className="self-start"
          loading={view.isLoadingEarlier}
          onClick={view.showEarlier}
        >
          Show earlier steps
        </Button>
      ) : null}
      <ol className="divide-y divide-separator">
        {instructions ? (
          <li>
            <Instructions text={instructions} />
          </li>
        ) : null}
        {steps.map((step) => (
          <li key={step.key} className="flex items-center gap-3 py-2.5">
            <span className="flex shrink-0">
              <RowIcon row={step} />
            </span>
            <Text
              as="span"
              variant="small"
              tone="secondary"
              className="min-w-0 truncate"
              title={step.fullText ?? step.text}
            >
              {step.text}
            </Text>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Instructions({ text }: { text: string }) {
  const [isOpen, setIsOpen] = useState(false);
  return (
    <div className="flex flex-col">
      <button
        type="button"
        aria-expanded={isOpen}
        onClick={() => setIsOpen(!isOpen)}
        className="flex items-center gap-3 rounded-md py-2.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        <Icon icon={RepeatIcon} size={16} tone="secondary" />
        <Text as="span" variant="small" tone="secondary">
          Started from the routine&apos;s instructions
        </Text>
        <Icon
          icon={ArrowDown01Icon}
          size={14}
          tone="muted"
          motion="transform"
          className={cn("ml-auto shrink-0", isOpen && "rotate-180")}
        />
      </button>
      {isOpen ? (
        <Text
          variant="small"
          tone="secondary"
          className="mb-3 ml-7 whitespace-pre-line"
        >
          {text}
        </Text>
      ) : null}
    </div>
  );
}
