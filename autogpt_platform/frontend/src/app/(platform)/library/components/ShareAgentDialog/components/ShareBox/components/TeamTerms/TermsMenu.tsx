import {
  ArrowTurnBackwardIcon,
  ArrowUp02Icon,
  Cancel01Icon,
  EyeIcon,
  PlayIcon,
} from "@hugeicons/core-free-icons";

import { Icon } from "@/components/atoms/Icon/Icon";
import { GrantCapability } from "@/services/org-team/grants";
import {
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
} from "@/components/molecules/DropdownMenu/DropdownMenu";

import {
  keptIfNotEveryChange,
  sendChangesWords,
} from "../../../../keptVersion";
import { namesInPutBack } from "./helpers";
import type { TermsProps } from "./TeamTerms";

const EVERY_CHANGE = "every-change";
const KEEPS = "keeps";

interface Props extends TermsProps {
  onShowDays: () => void;
  /** Leaves the focus where it is as the menu closes. */
  keepsFocus: boolean;
}

export function TermsMenu({
  names,
  capability,
  kept,
  earlier,
  onChangeLevel,
  onChangeKept,
  onSendChanges,
  onShowDays,
  keepsFocus,
  onStop,
}: Props) {
  const getsEveryChange = kept.kind === "every-change";

  function handleLevel(next: string) {
    if (next !== capability) onChangeLevel(next);
  }

  function handleKept(next: string) {
    if ((next === EVERY_CHANGE) !== getsEveryChange)
      onChangeKept(next === EVERY_CHANGE);
  }

  return (
    <DropdownMenuContent
      align="end"
      className="w-80"
      onCloseAutoFocus={(event) => {
        if (keepsFocus) event.preventDefault();
      }}
    >
      <DropdownMenuRadioGroup
        value={capability}
        onValueChange={handleLevel}
        aria-label={`What ${names.inside} can do`}
      >
        <DropdownMenuRadioItem value={GrantCapability.Execute}>
          <Icon icon={PlayIcon} size={16} className="mr-2" />
          Can run
        </DropdownMenuRadioItem>
        <DropdownMenuRadioItem value={GrantCapability.View}>
          <Icon icon={EyeIcon} size={16} className="mr-2" />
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
        <DropdownMenuItem onSelect={onSendChanges}>
          <Icon icon={ArrowUp02Icon} size={16} className="mr-2 shrink-0" />
          {sendChangesWords(kept.since)}
        </DropdownMenuItem>
      ) : null}
      {earlier ? (
        <DropdownMenuItem onSelect={onShowDays}>
          <Icon
            icon={ArrowTurnBackwardIcon}
            size={16}
            className="mr-2 shrink-0"
          />
          Put {namesInPutBack(names).inside} back to an earlier day…
        </DropdownMenuItem>
      ) : null}
      <DropdownMenuSeparator />
      <DropdownMenuItem tone="danger" onSelect={onStop}>
        <Icon icon={Cancel01Icon} size={16} className="mr-2 shrink-0" />
        Stop sharing with {names.inside}
      </DropdownMenuItem>
    </DropdownMenuContent>
  );
}
