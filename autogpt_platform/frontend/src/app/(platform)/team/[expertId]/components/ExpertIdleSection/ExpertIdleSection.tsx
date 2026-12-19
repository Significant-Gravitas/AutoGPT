"use client";

import { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import { Textarea } from "@/components/atoms/Textarea/Textarea";
import Link from "next/link";
import {
  MAX_COOLDOWN_MINUTES,
  MAX_IDLE_MINUTES,
  MAX_PROMPT_CHARS,
  MIN_IDLE_MINUTES,
  timezoneOptions,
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
    isRetrying,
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
    canSave,
    isPending,
    isSaving,
    submit,
    pauseInstruction,
    resumeInstruction,
    removeInstruction,
  } = useExpertIdleSection({ expert });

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
        while. It runs once as a turn, never while {expert.name} is working or
        was just messaged, and stops when its spend limit is reached. Only you
        can see or change this.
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
        <div
          role="alert"
          className="border-red-200 bg-red-50 mt-4 flex items-center justify-between gap-3 rounded-lg border p-3"
        >
          <Text variant="small" tone="danger">
            Could not load the saved idle instructions. Saving is off until they
            load, so nothing is overwritten.
          </Text>
          <Button
            type="button"
            size="small"
            variant="secondary"
            onClick={retryLoad}
            loading={isRetrying}
          >
            Retry
          </Button>
        </div>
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
            <div className="flex flex-col gap-1.5">
              <label htmlFor="expert-idle-workflow">
                <Text variant="small" weight="medium" as="span">
                  Workflow to run
                </Text>
              </label>
              <select
                id="expert-idle-workflow"
                value={workflowId}
                onChange={(event) => setWorkflowId(event.target.value)}
                className="agpt-border-input rounded-md border bg-canvas px-3 py-2 text-body"
              >
                <option value="">None</option>
                {expert.workflows.map((workflow) => (
                  <option key={workflow.id} value={workflow.id}>
                    {workflow.name ?? "Untitled workflow"}
                  </option>
                ))}
              </select>
            </div>
          ) : null}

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
                  ? `Enter 1 to ${MAX_COOLDOWN_MINUTES} minutes, or leave empty`
                  : undefined
              }
              onChange={(event) => setCooldownMinutes(event.target.value)}
              wrapperClassName="!mb-0"
            />
          </div>

          <label className="flex items-start gap-2">
            <input
              type="checkbox"
              className="mt-1"
              checked={countAutomation}
              onChange={(event) => setCountAutomation(event.target.checked)}
            />
            <span className="flex flex-col">
              <Text variant="small" weight="medium" as="span">
                Count routines and scheduled chats as activity
              </Text>
              <Text variant="small" tone="secondary" as="span">
                Off: only chats you start count, so {expert.name} still counts
                as idle while its routines run. This idle run&apos;s own chat
                never counts.
              </Text>
            </span>
          </label>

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
                <label key={day.value} className="flex items-center gap-1">
                  <input
                    type="checkbox"
                    checked={activeDays.includes(day.value)}
                    onChange={() => toggleDay(day.value)}
                  />
                  <Text variant="small" as="span">
                    {day.label}
                  </Text>
                </label>
              ))}
            </div>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div className="flex flex-col gap-1.5">
                <label htmlFor="expert-idle-start">
                  <Text variant="small" as="span">
                    From
                  </Text>
                </label>
                <input
                  id="expert-idle-start"
                  type="time"
                  value={startTime}
                  onChange={(event) => setStartTime(event.target.value)}
                  className="agpt-border-input rounded-md border bg-canvas px-3 py-2 text-body"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <label htmlFor="expert-idle-end">
                  <Text variant="small" as="span">
                    Until
                  </Text>
                </label>
                <input
                  id="expert-idle-end"
                  type="time"
                  value={endTime}
                  onChange={(event) => setEndTime(event.target.value)}
                  className="agpt-border-input rounded-md border bg-canvas px-3 py-2 text-body"
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <label htmlFor="expert-idle-timezone">
                  <Text variant="small" as="span">
                    Timezone
                  </Text>
                </label>
                <select
                  id="expert-idle-timezone"
                  value={timezone}
                  onChange={(event) => setTimezone(event.target.value)}
                  className="agpt-border-input rounded-md border bg-canvas px-3 py-2 text-body"
                >
                  {timezoneOptions(timezone).map((zone) => (
                    <option key={zone} value={zone}>
                      {zone}
                    </option>
                  ))}
                </select>
              </div>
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
              <Button
                type="button"
                size="small"
                variant="secondary"
                disabled={isPending}
                onClick={saved.paused ? resumeInstruction : pauseInstruction}
              >
                {saved.paused ? "Resume" : "Pause"}
              </Button>
              <Button
                type="button"
                size="small"
                variant="secondary"
                disabled={isPending}
                onClick={removeInstruction}
              >
                Remove
              </Button>
            </>
          ) : null}
          <Button
            type="submit"
            size="small"
            variant="primary"
            disabled={!canSave || isPending}
            loading={isSaving}
          >
            Save
          </Button>
        </div>
      </form>
    </section>
  );
}
