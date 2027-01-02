"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Input } from "@/components/atoms/Input/Input";
import { Label } from "@/components/atoms/Label/Label";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { Textarea } from "@/components/atoms/Textarea/Textarea";
import { TimeInput } from "@/components/atoms/TimeInput/TimeInput";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import Link from "next/link";
import { useState } from "react";
import { RemoveIdleDialog } from "./components/RemoveIdleDialog";
import { NO_WORKFLOW, timezoneOptions, workflowOptions } from "./helpers";
import {
  MAX_COOLDOWN_MINUTES,
  MAX_IDLE_MINUTES,
  MAX_PROMPT_CHARS,
  MIN_IDLE_MINUTES,
  useExpertIdleSection,
  WEEKDAYS,
} from "./useExpertIdleSection";

interface Props {
  expert: Expert;
}

export function ExpertIdleSection({ expert }: Props) {
  const {
    saved,
    isLoading,
    loadFailed,
    retryLoad,
    prompt,
    setPrompt,
    workflowId,
    setWorkflowId,
    idleMinutes,
    setIdleMinutes,
    cooldownMinutes,
    setCooldownMinutes,
    countAutomation,
    setCountAutomation,
    activeDays,
    toggleDay,
    startTime,
    setStartTime,
    endTime,
    setEndTime,
    timezone,
    setTimezone,
    hoursError,
    idleInvalid,
    cooldownInvalid,
    promptTooLong,
    useServices,
    setUseServices,
    needsServices,
    canSave,
    isPending,
    isSaving,
    submit,
    pauseInstruction,
    resumeInstruction,
    removeInstruction,
  } = useExpertIdleSection({ expert });
  const { offReason } = useOrgWork();
  const [isRemoveOpen, setIsRemoveOpen] = useState(false);

  function confirmRemove() {
    setIsRemoveOpen(false);
    removeInstruction();
  }

  return (
    <section
      aria-label={`${expert.name} idle instructions`}
      className="rounded-xl border border-border-base bg-surface p-4"
    >
      <Text variant="large" weight="medium">
        Idle instructions
      </Text>
      <Text variant="small" tone="secondary" className="mt-1">
        What {expert.name} does on its own once it has been left alone for a
        while. Each run is one turn: once per quiet spell, or again every
        cooldown if you set one. It never starts while {expert.name} is working
        or was just messaged, and stops when its spend limit is reached. Only
        you can see or change this.
      </Text>

      {saved ? (
        <div className="mt-3 flex flex-col gap-1">
          <Text variant="small" tone="secondary">
            {saved.paused ? "Paused. " : ""}
            {saved.last_run_at ? (
              <>
                Last ran <RelativeTime date={saved.last_run_at} />
                {saved.last_run_session_id ? (
                  <>
                    {" "}
                    <Link
                      className="underline"
                      href={`/copilot?sessionId=${encodeURIComponent(saved.last_run_session_id)}`}
                    >
                      See what it did
                    </Link>
                  </>
                ) : null}
                .
              </>
            ) : (
              "It has not run yet."
            )}
          </Text>
          {saved.last_skip_reason ? (
            <Text variant="small" tone="muted">
              Last skipped: {saved.last_skip_reason}
            </Text>
          ) : null}
        </div>
      ) : null}

      {loadFailed ? (
        <ErrorCard
          context="idle instructions"
          hint="Could not load the saved idle instructions. Saving is off until they load, so nothing is overwritten."
          onRetry={retryLoad}
        />
      ) : null}

      <form onSubmit={submit} className="mt-4 flex flex-col gap-4">
        <fieldset
          className="flex flex-col gap-4"
          disabled={isLoading || loadFailed || isPending}
        >
          <div className="flex flex-col gap-1.5">
            <label htmlFor="expert-idle-prompt">
              <Text variant="small" weight="medium" as="span">
                Prompt
              </Text>
            </label>
            <Textarea
              id="expert-idle-prompt"
              value={prompt}
              maxLength={MAX_PROMPT_CHARS + 200}
              placeholder="e.g. Check the open pull requests and tell me which are stuck."
              onChange={(event) => setPrompt(event.target.value)}
            />
            {promptTooLong ? (
              <Text variant="small" tone="danger">
                Keep it under {MAX_PROMPT_CHARS} characters.
              </Text>
            ) : null}
          </div>

          {expert.workflows.length > 0 ? (
            <Select
              id="expert-idle-workflow"
              size="small"
              label="Workflow to run"
              labelVariant="small"
              value={workflowId || NO_WORKFLOW}
              // Radix reports "" while a new value is being matched to its
              // item, which is never a choice.
              onValueChange={(value) => {
                if (value) setWorkflowId(value === NO_WORKFLOW ? "" : value);
              }}
              options={workflowOptions(expert.workflows)}
              disabled={isLoading || loadFailed || isPending}
              wrapperClassName="!mb-0"
            />
          ) : null}

          <div className="flex items-start gap-2">
            <Checkbox
              id="expert-idle-use-services"
              checked={useServices}
              onCheckedChange={(checked) => setUseServices(checked === true)}
              aria-describedby="expert-idle-use-services-hint"
            />
            <div className="flex flex-col gap-1">
              <Label htmlFor="expert-idle-use-services">
                Use my connected services
              </Label>
              <Text
                id="expert-idle-use-services-hint"
                variant="small"
                tone="secondary"
              >
                Off: idle runs can read (web pages too), search and draft, but
                can&apos;t run workflows, post messages or act through your
                connections. Nobody watches an idle run.
              </Text>
              {needsServices ? (
                <Text variant="small" tone="danger">
                  Turn this on to run a workflow.
                </Text>
              ) : null}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <Input
              id="expert-idle-minutes"
              size="small"
              type="number"
              label="Idle for (minutes)"
              labelVariant="small"
              value={idleMinutes}
              error={
                idleInvalid
                  ? `Enter ${MIN_IDLE_MINUTES} to ${MAX_IDLE_MINUTES} minutes`
                  : undefined
              }
              onChange={(event) => setIdleMinutes(event.target.value)}
              wrapperClassName="!mb-0"
            />
            <Input
              id="expert-idle-cooldown"
              size="small"
              type="number"
              label="Cooldown (minutes, optional)"
              labelVariant="small"
              placeholder="Run once per quiet spell"
              value={cooldownMinutes}
              error={
                cooldownInvalid
                  ? `Enter ${MIN_IDLE_MINUTES} to ${MAX_COOLDOWN_MINUTES} minutes, or leave empty`
                  : undefined
              }
              onChange={(event) => setCooldownMinutes(event.target.value)}
              wrapperClassName="!mb-0"
            />
          </div>

          <div className="flex items-start gap-2">
            <Checkbox
              id="expert-idle-count-automation"
              checked={countAutomation}
              onCheckedChange={(checked) =>
                setCountAutomation(checked === true)
              }
              aria-describedby="expert-idle-count-automation-hint"
            />
            <div className="flex flex-col gap-1">
              <Label htmlFor="expert-idle-count-automation">
                Count routines and scheduled chats as activity
              </Label>
              <Text
                id="expert-idle-count-automation-hint"
                variant="small"
                tone="secondary"
              >
                Off: only chats you start, and messages you send, count, so{" "}
                {expert.name} still counts as idle while its routines run. The
                chat of the latest idle run counts only for what you write in
                it.
              </Text>
            </div>
          </div>

          <fieldset className="flex flex-col gap-3">
            <legend>
              <Text variant="small" weight="medium" as="span">
                Active hours (optional)
              </Text>
            </legend>
            <Text variant="small" tone="secondary">
              Only start a run on these days and between these times. Leave
              everything empty to allow any time.
            </Text>
            <div className="flex flex-wrap gap-3">
              {WEEKDAYS.map((day) => (
                <div key={day.value} className="flex items-center gap-1">
                  <Checkbox
                    id={`expert-idle-day-${day.value}`}
                    checked={activeDays.includes(day.value)}
                    onCheckedChange={() => toggleDay(day.value)}
                  />
                  <Label htmlFor={`expert-idle-day-${day.value}`}>
                    {day.label}
                  </Label>
                </div>
              ))}
            </div>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <TimeInput
                id="expert-idle-start"
                size="small"
                label="From"
                value={startTime}
                onChange={setStartTime}
                wrapperClassName="!mb-0"
              />
              <TimeInput
                id="expert-idle-end"
                size="small"
                label="Until"
                value={endTime}
                onChange={setEndTime}
                wrapperClassName="!mb-0"
              />
              <Select
                id="expert-idle-timezone"
                size="small"
                label="Timezone"
                labelVariant="small"
                value={timezone}
                onValueChange={(value) => {
                  if (value) setTimezone(value);
                }}
                options={timezoneOptions(timezone).map((zone) => ({
                  value: zone,
                  label: zone,
                }))}
                disabled={isLoading || loadFailed || isPending}
                wrapperClassName="!mb-0"
              />
            </div>
            {hoursError ? (
              <Text variant="small" tone="danger">
                {hoursError}
              </Text>
            ) : null}
          </fieldset>
        </fieldset>

        <div className="flex flex-wrap justify-end gap-2">
          {saved ? (
            <>
              {saved.paused ? (
                <WorkButton
                  type="button"
                  size="small"
                  variant="secondary"
                  disabled={isPending}
                  offReason={offReason}
                  onClick={resumeInstruction}
                >
                  Resume
                </WorkButton>
              ) : (
                <Button
                  type="button"
                  size="small"
                  variant="secondary"
                  disabled={isPending}
                  onClick={pauseInstruction}
                >
                  Pause
                </Button>
              )}
              <Button
                type="button"
                size="small"
                variant="secondary"
                disabled={isPending}
                onClick={() => setIsRemoveOpen(true)}
              >
                Remove
              </Button>
            </>
          ) : null}
          <WorkButton
            type="submit"
            size="small"
            variant="primary"
            disabled={!canSave || isPending}
            offReason={offReason}
            loading={isSaving}
          >
            Save
          </WorkButton>
        </div>
      </form>
      <RemoveIdleDialog
        expertName={expert.name}
        open={isRemoveOpen}
        onClose={() => setIsRemoveOpen(false)}
        onConfirm={confirmRemove}
      />
    </section>
  );
}
