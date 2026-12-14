"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import { jobTitleExampleFor } from "../categories";
import {
  BUDGET_OPTIONS,
  CUSTOM_VOICE_MAX_LENGTH,
  isBudgetChoice,
  isVoiceChoice,
  JOB_TITLE_MAX_LENGTH,
  VOICE_OPTIONS,
  voiceSampleFor,
} from "../helpers";
import type { useCreateExpertDialog } from "../useCreateExpertDialog";
import { useSkillsAvailability } from "../useSkillsAvailability";
import { AttachmentTile } from "./AttachmentField/AttachmentTile";

const VOICE_SAMPLE_ID = "create-expert-voice-sample";
const BUDGET_HINT_ID = "create-expert-budget-hint";

interface Props {
  dialog: ReturnType<typeof useCreateExpertDialog>;
}

export function AdvancedFields({ dialog }: Props) {
  const { form, update } = dialog;
  const { hasSkillsToOffer } = useSkillsAvailability();
  const voiceSample = voiceSampleFor(form.voice);

  return (
    <div className="flex flex-col gap-5">
      <Button
        type="button"
        variant="secondary"
        size="small"
        leadingIcon={ArrowLeft02Icon}
        onClick={() => dialog.openView("basic")}
        data-stage-focus="advanced"
        className="self-start"
      >
        Back
      </Button>
      <Input
        id="create-expert-job-title"
        label="Job title"
        labelVariant="body"
        size="small"
        value={form.jobTitle}
        onChange={(event) => update({ jobTitle: event.target.value })}
        placeholder={`e.g. ${jobTitleExampleFor(form.category)}`}
        maxLength={JOB_TITLE_MAX_LENGTH}
        autoComplete="off"
        wrapperClassName="mb-0"
      />
      <div className="flex flex-col gap-1.5">
        <Select
          id="create-expert-voice"
          label="Writing voice"
          labelVariant="body"
          size="small"
          value={form.voice}
          onValueChange={(value) => {
            if (isVoiceChoice(value)) update({ voice: value });
          }}
          options={VOICE_OPTIONS}
          aria-describedby={voiceSample ? VOICE_SAMPLE_ID : undefined}
          wrapperClassName="mb-0"
        />
        {voiceSample ? (
          <Text id={VOICE_SAMPLE_ID} variant="small" tone="muted">
            “{voiceSample.text}”
          </Text>
        ) : null}
      </div>
      {form.voice === "custom" ? (
        <Input
          id="create-expert-custom-voice"
          type="textarea"
          label="A sample of your writing"
          labelVariant="body"
          size="small"
          value={form.customVoice}
          onChange={(event) => update({ customVoice: event.target.value })}
          placeholder="Paste a few sentences you wrote, and they will match the style."
          rows={3}
          maxLength={CUSTOM_VOICE_MAX_LENGTH}
          wrapperClassName="mb-0"
        />
      ) : null}
      <div className="flex flex-col gap-1.5">
        <Select
          id="create-expert-budget"
          label="Weekly budget"
          labelVariant="body"
          size="small"
          value={form.budget}
          onValueChange={(value) => {
            if (isBudgetChoice(value)) update({ budget: value });
          }}
          options={BUDGET_OPTIONS}
          aria-describedby={BUDGET_HINT_ID}
          wrapperClassName="mb-0"
        />
        <Text id={BUDGET_HINT_ID} variant="small" tone="muted">
          The most they can spend on work each week.
        </Text>
      </div>
      {form.budget === "custom" ? (
        <Input
          id="create-expert-custom-budget"
          label="Weekly budget in dollars"
          labelVariant="body"
          size="small"
          inputMode="decimal"
          value={form.customBudget}
          onChange={(event) => update({ customBudget: event.target.value })}
          placeholder="e.g. 7.50"
          error={dialog.budgetError ?? undefined}
          autoComplete="off"
          wrapperClassName="mb-0"
        />
      ) : null}
      <div className="flex flex-col gap-2">
        <Text variant="body" weight="medium" as="span">
          What they start with
        </Text>
        <div className="grid grid-cols-2 gap-3">
          <AttachmentTile
            scope="workflows"
            attachments={dialog.workflows}
            onOpen={() => dialog.openView("workflows")}
          />
          {hasSkillsToOffer || dialog.skills.length > 0 ? (
            <AttachmentTile
              scope="skills"
              attachments={dialog.skills}
              onOpen={() => dialog.openView("skills")}
            />
          ) : null}
        </div>
      </div>
    </div>
  );
}
