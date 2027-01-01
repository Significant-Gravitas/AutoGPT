import { useEffect, useRef, useState } from "react";

import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { CronScheduler } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/modals/ScheduleAgentModal/components/CronScheduler/CronScheduler";
import { Button } from "@/components/atoms/Button/Button";
import { DateTimeInput } from "@/components/atoms/DateTimeInput/DateTimeInput";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { WithTimeZone } from "@/app/(platform)/experts/components/WithTimeZone";
import type { ReaderTimeZone } from "@/services/experts/useReaderTimeZone";
import { RoutineNotice } from "@/components/molecules/RoutineNotice/RoutineNotice";

import { NEW_ROUTINE, type RoutineRequests } from "../useRoutineRequests";
import type { ShownRoutine } from "../useRoutinesTab";
import { useRoutineForm } from "../useRoutineForm";
import { Instructions } from "./Instructions";
import { Part } from "./Part";

interface Props {
  /** The routine to change; none to add one. */
  shown: ShownRoutine | null;
  expertName: string;
  zone: ReaderTimeZone;
  /** Why none can be added now: the plan has stopped, maybe since this opened. */
  offReason: string | null;
  requests: RoutineRequests;
  onClose: () => void;
  /** The new routine is off until it is switched on. */
  onAdded: (routine: TeamExpertRoutine) => void;
  /** Changed, and theirs from now on. */
  onNewNotice: (routine: TeamExpertRoutine, notice: string) => void;
}

export function RoutineForm({
  shown,
  expertName,
  zone,
  offReason,
  requests,
  onClose,
  onAdded,
  onNewNotice,
}: Props) {
  const form = useRoutineForm({
    shown,
    timeZone: zone.known,
    requests,
    onClose,
    onAdded,
    onNewNotice,
  });

  // Changing one still works then.
  const addingOff = shown ? null : offReason;

  return (
    <Dialog
      title={shown ? `Change “${shown.routine.title}”` : "Add a routine"}
      className="max-w-[36rem] min-w-0"
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <form onSubmit={form.save} className="flex flex-col gap-4">
          {form.change?.line ? (
            <ChangeLine line={form.change.line} stops={form.change.stops} />
          ) : null}
          <div className="flex flex-col gap-1.5">
            <Input
              id="routine-title"
              label="Name"
              value={form.title}
              maxLength={200}
              required
              wrapperClassName="mb-0"
              onChange={(event) => form.setTitle(event.target.value)}
            />
            <NewerText text={form.newerTitle} />
          </div>
          <div className="flex flex-col gap-1.5">
            <Input
              id="routine-prompt"
              label={`What should ${expertName} do?`}
              type="textarea"
              rows={6}
              value={form.prompt}
              maxLength={20000}
              required
              wrapperClassName="mb-0"
              onChange={(event) => form.setPrompt(event.target.value)}
            />
            <NewerText text={form.newerPrompt} />
            <Text variant="small" tone="muted">
              Say what to look at and what to give back. A routine reads and
              writes its result. It sends and changes nothing.
            </Text>
          </div>
          <Part title="When" size="field">
            {form.isTimeOpen ? (
              <>
                {shown ? (
                  <div className="flex flex-wrap items-center gap-x-3">
                    <Text as="span" variant="body" tone="secondary">
                      Now: {shown.words.times}
                    </Text>
                    <Button
                      type="button"
                      variant="link"
                      size="inline-xs"
                      onClick={form.keepTime}
                    >
                      Keep it
                    </Button>
                  </div>
                ) : null}
                <WithTimeZone zone={zone}>
                  <TimeFields form={form} />
                  <Text variant="small" tone="muted">
                    Times are in your time zone, {zone.timeZone}. A routine can
                    run once an hour at most.
                  </Text>
                </WithTimeZone>
              </>
            ) : (
              <div className="flex items-center gap-3">
                <Text as="span" variant="body" tone="secondary">
                  {shown?.words.times}
                </Text>
                <Button
                  type="button"
                  variant="link"
                  size="inline-xs"
                  onClick={form.openTime}
                >
                  Change the time
                </Button>
              </div>
            )}
          </Part>
          {form.makesResponsible ? (
            <Part title="What you take on" size="field">
              <Text variant="body" tone="secondary">
                Saving makes you responsible for it.
              </Text>
              {shown?.routine.notice ? (
                <>
                  <Text variant="body" tone="secondary">
                    This is for how it is now. The note for your change shows as
                    soon as it is saved.
                  </Text>
                  <RoutineNotice notice={shown.routine.notice} />
                </>
              ) : null}
            </Part>
          ) : null}
          <Dialog.Footer>
            <Button
              type="button"
              variant="secondary"
              size="small"
              onClick={onClose}
            >
              Cancel
            </Button>
            <ReadOnlyReasonTooltip reason={addingOff}>
              <Button
                type="submit"
                size="small"
                loading={requests.isPending(shown?.routine.id ?? NEW_ROUTINE)}
                disabled={!form.canSave || addingOff !== null}
              >
                {shown ? "Save changes" : "Add routine"}
              </Button>
            </ReadOnlyReasonTooltip>
          </Dialog.Footer>
        </form>
      </Dialog.Content>
    </Dialog>
  );
}

interface ChangeLineProps {
  line: string;
  stops: number;
}

function ChangeLine({ line, stops }: ChangeLineProps) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (stops === 0) return;
    ref.current?.scrollIntoView?.({ block: "nearest" });
    // It may be in sight already, so the press has to show something else.
    ref.current?.focus({ preventScroll: true });
  }, [stops]);
  return (
    <div
      ref={ref}
      role="status"
      tabIndex={-1}
      // The dialog cuts off what stands outside.
      className="m-0.5 scroll-m-1 rounded-lg py-1 outline-none focus:px-2 focus:ring-2 focus:ring-focus"
    >
      <Text variant="small" tone="warning">
        {line}
      </Text>
    </div>
  );
}

/** What somebody else has saved there, under what was typed. */
function NewerText({ text }: { text: string | null }) {
  return text === null ? null : <Instructions text={`Now: ${text}`} />;
}

function TimeFields({ form }: { form: ReturnType<typeof useRoutineForm> }) {
  const [isPicking, setIsPicking] = useState(false);
  return (
    <TabsLine
      variant="pill"
      value={form.isOnce ? "once" : "repeats"}
      onValueChange={(value) => form.setIsOnce(value === "once")}
    >
      <TabsLineList aria-label="When">
        <TabsLineTrigger value="repeats">Repeats</TabsLineTrigger>
        <TabsLineTrigger value="once">Once</TabsLineTrigger>
      </TabsLineList>
      {/* It keeps what was picked in it. */}
      <TabsLineContent
        value="repeats"
        forceMount
        className="data-[state=inactive]:hidden"
      >
        <CronScheduler
          initialCronExpression={form.oldCron ?? undefined}
          onCronExpressionChange={form.setCron}
        />
      </TabsLineContent>
      <TabsLineContent value="once">
        <DateTimeInput
          id="routine-once"
          label="Day and time"
          value={form.at}
          onChange={(value) => form.setAt(value ?? "")}
          onOpenChange={setIsPicking}
          error={isPicking ? undefined : form.timeError}
        />
      </TabsLineContent>
    </TabsLine>
  );
}
