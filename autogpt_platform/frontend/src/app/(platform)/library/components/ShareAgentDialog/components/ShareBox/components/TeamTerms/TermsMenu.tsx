import {
  ArrowUp02Icon,
  Cancel01Icon,
  EyeIcon,
  PlayIcon,
} from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
} from "@/components/molecules/DropdownMenu/DropdownMenu";

import { GrantCapability } from "../../../../helpers";
import { keptIfNotEveryChange } from "../../../../keptVersion";
import type { TermsProps } from "./TeamTerms";

const EVERY_CHANGE = "every-change";
const KEEPS = "keeps";

export function TermsMenu({
  names,
  capability,
  kept,
  onChangeLevel,
  onChangeKept,
  onSendChanges,
  onStop,
}: TermsProps) {
  const getsEveryChange = kept.kind === "every-change";

  function handleLevel(next: string) {
    if (next !== capability) onChangeLevel(next);
  }

  function handleKept(next: string) {
    if ((next === EVERY_CHANGE) !== getsEveryChange)
      onChangeKept(next === EVERY_CHANGE);
  }

  return (
    <DropdownMenuContent align="end" className="w-80">
      <DropdownMenuRadioGroup
        value={capability}
        onValueChange={handleLevel}
        aria-label={`What ${names.inside} can do`}
      >
        <DropdownMenuRadioItem
          value={GrantCapability.Execute}
          className="gap-2"
        >
          <Icon icon={PlayIcon} size={16} />
          Can run
        </DropdownMenuRadioItem>
        <DropdownMenuRadioItem value={GrantCapability.View} className="gap-2">
          <Icon icon={EyeIcon} size={16} />
          Can view
        </DropdownMenuRadioItem>
      </DropdownMenuRadioGroup>
      {kept.kind === "unknown" ? null : (
        <>
          <DropdownMenuSeparator />
          <DropdownMenuRadioGroup
            value={getsEveryChange ? EVERY_CHANGE : KEEPS}
            onValueChange={handleKept}
            aria-label="When this workflow changes"
          >
            <DropdownMenuRadioItem value={KEEPS}>
              {names.atStart} keeps it {keptIfNotEveryChange(kept)}
            </DropdownMenuRadioItem>
            <DropdownMenuRadioItem value={EVERY_CHANGE}>
              {names.atStart} gets every change
            </DropdownMenuRadioItem>
          </DropdownMenuRadioGroup>
        </>
      )}
      {kept.kind === "older" ? (
        <DropdownMenuItem onSelect={onSendChanges} className="gap-2">
          <Icon icon={ArrowUp02Icon} size={16} className="shrink-0" />
          Send them the changes since {kept.since}
        </DropdownMenuItem>
      ) : null}
      <DropdownMenuSeparator />
      <DropdownMenuItem tone="danger" onSelect={onStop} className="gap-2">
        <Icon icon={Cancel01Icon} size={16} className="shrink-0" />
        Stop sharing with {names.inside}
      </DropdownMenuItem>
    </DropdownMenuContent>
  );
}
