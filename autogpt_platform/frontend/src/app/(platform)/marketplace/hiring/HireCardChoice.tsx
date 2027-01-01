import { Text } from "@/components/atoms/Text/Text";
import {
  MultiSelector,
  MultiSelectorTrigger,
} from "@/components/molecules/MultiSelect/MultiSelect";
import type { Org } from "@/services/org-team/store";
import { forwardRef, type HTMLAttributes } from "react";
import { describeChip } from "./HireChip";
import { HireForField } from "./HireForField";
import { HireForMenu } from "./HireForMenu";
import { HireLine } from "./HirePanel";
import type { HireFor } from "./useHireFor";
import type { Hiring } from "./useHiring";
import { useIsPhone } from "./useIsPhone";

interface Props {
  expertName: string;
  company: Org;
  hiring: Hiring;
  isHiring: boolean;
}

/** Who the hire is for, over the hire card's button. Somebody who may hire for
 *  no team has no choice, and reads what the hire means. */
export function HireCardChoice({
  expertName,
  company,
  hiring,
  isHiring,
}: Props) {
  const { hireFor } = hiring;
  const isPhone = useIsPhone();
  const line = <HireLine expertName={expertName} hiring={hiring} />;
  if (!hireFor.canPickTeams) return line;

  return (
    <>
      <Text variant="body" weight="medium" tone="primary" aria-hidden>
        Hire for
      </Text>
      {isPhone ? (
        <HireForMenu
          expertName={expertName}
          company={company}
          hiring={hiring}
          isHiring={isHiring}
          trigger={<PhoneField hireFor={hireFor} />}
        />
      ) : (
        <HireForField
          expertName={expertName}
          company={company}
          hireFor={hireFor}
        />
      )}
      {line}
    </>
  );
}

interface PhoneFieldProps extends HTMLAttributes<HTMLElement> {
  hireFor: HireFor;
}

// The field as it looks closed. A tap opens the drawer, whose field is typed in.
const PhoneField = forwardRef<HTMLDivElement, PhoneFieldProps>(
  function PhoneField({ hireFor, onClick, ...props }, ref) {
    return (
      <MultiSelector
        variant="field"
        values={hireFor.pickedIDs}
        onValuesChange={hireFor.pick}
        describeValue={(id) => describeChip(id, hireFor.hiringTeams)}
      >
        <MultiSelectorTrigger
          ref={ref}
          onClick={(event) => {
            const isRemoving =
              event.target instanceof Element &&
              event.target.closest('[data-slot="multi-select-remove"]');
            if (!isRemoving) onClick?.(event);
          }}
        >
          <button
            type="button"
            {...props}
            aria-label="Hire for"
            className="h-9 flex-1 px-2 text-left text-placeholder outline-none"
            // The list's own keys would take Enter from this button.
            onKeyDown={(event) => event.stopPropagation()}
          >
            Search your teams
          </button>
        </MultiSelectorTrigger>
      </MultiSelector>
    );
  },
);
