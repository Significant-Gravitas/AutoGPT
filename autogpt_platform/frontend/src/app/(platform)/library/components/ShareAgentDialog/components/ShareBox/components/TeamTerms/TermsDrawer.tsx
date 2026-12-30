import { ArrowUp02Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";

import { GrantCapability } from "../../../../helpers";
import { keptIfNotEveryChange } from "../../../../keptVersion";
import { ChoiceWords } from "../ChoiceWords";
import type { TermsProps } from "./TeamTerms";

interface Props extends TermsProps {
  /** The team, its size and since when it has the workflow. */
  head: ReactNode;
  isOpen: boolean;
  setIsOpen: (isOpen: boolean) => void;
}

export function TermsDrawer({
  names,
  capability,
  kept,
  head,
  isOpen,
  setIsOpen,
  onChangeLevel,
  onChangeKept,
  onSendChanges,
  onStop,
}: Props) {
  const getsEveryChange = kept.kind === "every-change";

  // Closes first: what happens shows on the team's row.
  function choose(isChange: boolean, action: () => void) {
    setIsOpen(false);
    if (isChange) action();
  }

  return (
    <Dialog
      controlled={{ isOpen, set: setIsOpen }}
      title={`What ${names.inside} gets`}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          {head}
          <div
            role="radiogroup"
            aria-label={`What ${names.inside} can do`}
            className="flex flex-col rounded-xl border border-border-base p-1"
          >
            <TeamChoice
              isSelected={capability === GrantCapability.Execute}
              isDrawer={false}
              onSelect={() =>
                choose(capability !== GrantCapability.Execute, () =>
                  onChangeLevel(GrantCapability.Execute),
                )
              }
            >
              <ChoiceWords title="Can run" line="Run it and look inside." />
            </TeamChoice>
            <TeamChoice
              isSelected={capability === GrantCapability.View}
              isDrawer={false}
              onSelect={() =>
                choose(capability !== GrantCapability.View, () =>
                  onChangeLevel(GrantCapability.View),
                )
              }
            >
              <ChoiceWords title="Can view" line="Look inside. No running." />
            </TeamChoice>
          </div>
          {kept.kind === "unknown" ? null : (
            <div className="flex flex-col gap-1.5">
              <Text
                variant="small"
                weight="medium"
                tone="secondary"
                id="terms-when-it-changes"
              >
                When this workflow changes
              </Text>
              <div
                role="radiogroup"
                aria-labelledby="terms-when-it-changes"
                className="flex flex-col rounded-xl border border-border-base p-1"
              >
                <TeamChoice
                  isSelected={!getsEveryChange}
                  isDrawer={false}
                  onSelect={() =>
                    choose(getsEveryChange, () => onChangeKept(false))
                  }
                >
                  <ChoiceWords
                    title={`${names.atStart} keeps it ${keptIfNotEveryChange(kept)}`}
                    line="Until you send them the changes."
                  />
                </TeamChoice>
                <TeamChoice
                  isSelected={getsEveryChange}
                  isDrawer={false}
                  onSelect={() =>
                    choose(!getsEveryChange, () => onChangeKept(true))
                  }
                >
                  <ChoiceWords
                    title={`${names.atStart} gets every change`}
                    line="As soon as it is saved, even half-finished."
                  />
                </TeamChoice>
              </div>
            </div>
          )}
          <div className="flex flex-col gap-2">
            {kept.kind === "older" ? (
              <Button
                variant="secondary"
                leadingIcon={ArrowUp02Icon}
                onClick={() => choose(true, onSendChanges)}
                className="w-full"
              >
                Send them the changes since {kept.since}
              </Button>
            ) : null}
            <Button
              variant="ghost"
              tone="error-strong"
              onClick={() => choose(true, onStop)}
              className="w-full"
            >
              Stop sharing with {names.inside}
            </Button>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
