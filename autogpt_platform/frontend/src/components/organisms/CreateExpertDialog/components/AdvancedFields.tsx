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
import { AttachmentField } from "./AttachmentField/AttachmentField";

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
        variant="ghost"
        size="small"
        leadingIcon={ArrowLeft02Icon}
        onClick={dialog.openBasic}
        data-stage-focus="advanced"
        className="self-start"
      >
        Back
      </Button>
      <Input
        id="create-expert-job-title"
        label="Job title"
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
      <AttachmentField
        scope="workflows"
        label="Workflows"
        searchPlaceholder="Search marketplace and library workflows"
        emptyResultsHint="No matching workflows."
        attachments={dialog.workflows}
        setAttachments={dialog.setWorkflows}
        otherCount={dialog.skills.length}
      />
      {hasSkillsToOffer ? (
        <AttachmentField
          scope="skills"
          label="Skills"
          searchPlaceholder="Search library and marketplace skills"
          emptyResultsHint="No matching skills."
          attachments={dialog.skills}
          setAttachments={dialog.setSkills}
          otherCount={dialog.workflows.length}
        />
      ) : null}
    </div>
  );
}
