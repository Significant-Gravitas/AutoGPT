import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { type FormEvent, type ReactNode, useState } from "react";
import { SoulFields } from "./SoulFields";
import { useBottomScrollShadow } from "./useBottomScrollShadow";

interface Props {
  soul: ExpertSoulUpdate;
  updateField: (field: keyof ExpertSoulUpdate, value: string) => void;
  save: (event: FormEvent<HTMLFormElement>) => void;
  isPending: boolean;
  canSave: boolean;
  /** Throws away what was typed. */
  cancel: () => void;
  /** It shows what was typed before the panel was away. */
  isKept: boolean;
  /** Whose Soul somebody else has saved since this text was begun. */
  changedName: string | null;
  /** Under the fields: what else belongs to this expert's Soul. */
  children?: ReactNode;
}

export function SoulForm({
  soul,
  updateField,
  save,
  isPending,
  canSave,
  cancel,
  isKept,
  changedName,
  children,
}: Props) {
  const [scrollElement, setScrollElement] = useState<HTMLDivElement | null>(
    null,
  );
  const hasMoreBelow = useBottomScrollShadow(scrollElement);

  return (
    <form onSubmit={save} className="flex min-h-0 flex-1 flex-col">
      <div className="relative min-h-0 flex-1">
        <div
          ref={setScrollElement}
          className="h-full overflow-y-auto px-5 py-5"
        >
          <Text variant="small" tone="muted" className="mb-5">
            A living document that shapes every reply.
          </Text>
          {isKept || changedName ? (
            <Text variant="small" tone="warning" role="status" className="mb-5">
              {changedName
                ? `${changedName}'s Soul has changed since you wrote this. Save Soul replaces the newer text with yours. Cancel throws your text away.`
                : "Your changes are still here. They aren't saved yet."}
            </Text>
          ) : null}
          <SoulFields soul={soul} updateField={updateField} />
          {children}
        </div>
        <div
          aria-hidden="true"
          className={cn(
            "pointer-events-none absolute inset-x-0 bottom-0 h-10 bg-gradient-to-t from-surface-muted to-transparent transition-opacity duration-200",
            hasMoreBelow ? "opacity-100" : "opacity-0",
          )}
        />
      </div>
      <div className="flex shrink-0 justify-end gap-2 border-t border-t-border-base px-5 py-3">
        <Button type="button" variant="ghost" size="small" onClick={cancel}>
          Cancel
        </Button>
        <Button
          type="submit"
          variant="primary"
          size="small"
          loading={isPending}
          disabled={!canSave}
        >
          Save Soul
        </Button>
      </div>
    </form>
  );
}
