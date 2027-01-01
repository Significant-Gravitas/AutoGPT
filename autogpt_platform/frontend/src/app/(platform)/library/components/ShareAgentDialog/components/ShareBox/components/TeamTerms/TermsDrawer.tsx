import {
  ArrowTurnBackwardIcon,
  ArrowUp02Icon,
} from "@hugeicons/core-free-icons";
import { type ReactNode, useId, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { GrantCapability } from "@/services/org-team/grants";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";

import {
  keptIfNotEveryChange,
  sendChangesWords,
} from "../../../../keptVersion";
import { ChoiceGroup } from "../ChoiceGroup";
import { ChoiceWords } from "../ChoiceWords";
import { DayList } from "./DayList";
import { namesInPutBack } from "./helpers";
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
  earlier,
  head,
  isOpen,
  setIsOpen,
  onChangeLevel,
  onChangeKept,
  onSendChanges,
  onPutBack,
  onStop,
}: Props) {
  const getsEveryChange = kept.kind === "every-change";
  const labelId = useId();
  const [isListing, setIsListing] = useState(false);
  // Back from the days, the keyboard is on the button that opened them.
  const [isBack, setIsBack] = useState(false);
  const putBackNames = namesInPutBack(names);

  function setOpen(isOpen: boolean) {
    setIsOpen(isOpen);
    if (isOpen) return;
    setIsListing(false);
    setIsBack(false);
  }

  // Closes first: what happens shows on the team's row.
  function choose(isChange: boolean, action: () => void) {
    setOpen(false);
    if (isChange) action();
  }

  return (
    <Dialog
      controlled={{ isOpen, set: setOpen }}
      title={`What ${names.inside} gets`}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          {head}
          {isListing && earlier ? (
            <DayList
              names={putBackNames}
              earlier={earlier}
              getsEveryChange={getsEveryChange}
              isDrawer
              onPick={(day) =>
                choose(!day.isKept, () => onPutBack(day, putBackNames.atStart))
              }
              onCancel={() => {
                setIsListing(false);
                setIsBack(true);
              }}
            />
          ) : (
            <>
              <ChoiceGroup
                aria-label={`What ${names.inside} can do`}
                actsAtOnce
              >
                <TeamChoice
                  isSelected={capability === GrantCapability.Execute}
                  tabIndex={capability === GrantCapability.Execute ? 0 : -1}
                  isDrawer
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
                  tabIndex={capability === GrantCapability.View ? 0 : -1}
                  isDrawer
                  onSelect={() =>
                    choose(capability !== GrantCapability.View, () =>
                      onChangeLevel(GrantCapability.View),
                    )
                  }
                >
                  <ChoiceWords
                    title="Can view"
                    line="Look inside. No running."
                  />
                </TeamChoice>
              </ChoiceGroup>
              {kept.kind === "unknown" ? null : (
                <div className="flex flex-col gap-1.5">
                  <Text
                    variant="small"
                    weight="medium"
                    tone="secondary"
                    id={labelId}
                  >
                    When this workflow changes
                  </Text>
                  <ChoiceGroup aria-labelledby={labelId} actsAtOnce>
                    <TeamChoice
                      isSelected={!getsEveryChange}
                      tabIndex={!getsEveryChange ? 0 : -1}
                      isDrawer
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
                      tabIndex={getsEveryChange ? 0 : -1}
                      isDrawer
                      onSelect={() =>
                        choose(!getsEveryChange, () => onChangeKept(true))
                      }
                    >
                      <ChoiceWords
                        title={`${names.atStart} gets every change`}
                        line="As soon as it is saved, even half-finished."
                      />
                    </TeamChoice>
                  </ChoiceGroup>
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
                    {sendChangesWords(kept.since)}
                  </Button>
                ) : null}
                {earlier ? (
                  <Button
                    variant="secondary"
                    leadingIcon={ArrowTurnBackwardIcon}
                    autoFocus={isBack}
                    onClick={() => setIsListing(true)}
                    className="w-full"
                  >
                    Put {putBackNames.inside} back to an earlier day…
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
            </>
          )}
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
