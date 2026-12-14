import type { CreateRaisedExpertRequest } from "@/app/api/__generated__/models/createRaisedExpertRequest";
import type { ExpertAvatarRequestCategory } from "@/app/api/__generated__/models/expertAvatarRequestCategory";
import type { VoiceSample } from "@/app/api/__generated__/models/voiceSample";
import {
  buildVoicePreferences,
  type VoicePickChoice,
} from "@/components/organisms/VoicePicker/helpers";
import { creditsToUsdLabel, parseUsdToCredits } from "@/lib/credits";
import {
  categoryForRole,
  colorForCategory,
  DEFAULT_CATEGORY,
  roleFor,
} from "./categories";
import {
  toRaiseAttachments,
  type AttachmentDraft,
} from "./components/AttachmentField/helpers";

export const NAME_MAX_LENGTH = 100;
export const JOB_TITLE_MAX_LENGTH = 100;
export const ABOUT_MAX_LENGTH = 2000;
export const CUSTOM_VOICE_MAX_LENGTH = 3000;
export const DEFAULT_BUDGET_CREDITS = 500;
export const MAX_BUDGET_CREDITS = 1_000_000;

export const VOICE_SAMPLES: VoiceSample[] = [
  {
    label: "Concise and direct",
    text: "Here's what I found and what I'd do next. No fluff — just the decision and the reason behind it.",
  },
  {
    label: "Warm and detailed",
    text: "I dug into this for you and want to walk you through what stood out, why it matters, and where I think we should head together.",
  },
];

export type VoiceChoice = "later" | VoicePickChoice;

export const VOICE_OPTIONS: { value: VoiceChoice; label: string }[] = [
  { value: "later", label: "Decide later" },
  { value: "a", label: VOICE_SAMPLES[0].label },
  { value: "b", label: VOICE_SAMPLES[1].label },
  { value: "custom", label: "Match my own writing" },
];

// "default" sends no budget, so the expert follows the platform default even
// when that default changes later.
const BUDGET_CREDITS = {
  default: null,
  double: DEFAULT_BUDGET_CREDITS * 2,
  unlimited: 0,
} as const;

export type BudgetChoice = keyof typeof BUDGET_CREDITS | "custom";

export const BUDGET_OPTIONS: { value: BudgetChoice; label: string }[] = [
  {
    value: "default",
    label: `${creditsToUsdLabel(DEFAULT_BUDGET_CREDITS)} a week`,
  },
  {
    value: "double",
    label: `${creditsToUsdLabel(BUDGET_CREDITS.double)} a week`,
  },
  { value: "unlimited", label: "No weekly limit" },
  { value: "custom", label: "Custom amount" },
];

export interface CreateExpertForm {
  name: string;
  category: ExpertAvatarRequestCategory;
  about: string;
  jobTitle: string;
  voice: VoiceChoice;
  customVoice: string;
  budget: BudgetChoice;
  customBudget: string;
}

export const EMPTY_FORM: CreateExpertForm = {
  name: "",
  category: DEFAULT_CATEGORY,
  about: "",
  jobTitle: "",
  voice: "later",
  customVoice: "",
  budget: "default",
  customBudget: "",
};

/** A `?role=…` link opens the form on that role's area. */
export function formForRole(role: string | null | undefined): CreateExpertForm {
  return { ...EMPTY_FORM, category: categoryForRole(role) ?? DEFAULT_CATEGORY };
}

export function isVoiceChoice(value: string): value is VoiceChoice {
  return VOICE_OPTIONS.some((option) => option.value === value);
}

export function isBudgetChoice(value: string): value is BudgetChoice {
  return BUDGET_OPTIONS.some((option) => option.value === value);
}

export function voiceSampleFor(choice: VoiceChoice): VoiceSample | null {
  if (choice === "a") return VOICE_SAMPLES[0];
  if (choice === "b") return VOICE_SAMPLES[1];
  return null;
}

export function parseBudget(value: string): number | null {
  return parseUsdToCredits(value, MAX_BUDGET_CREDITS);
}

export function budgetErrorFor(form: CreateExpertForm): string | null {
  if (form.budget !== "custom") return null;
  if (parseBudget(form.customBudget) !== null) return null;
  return `Enter a dollar amount up to ${creditsToUsdLabel(MAX_BUDGET_CREDITS)}, like 7.50.`;
}

function weeklyBudgetFor(form: CreateExpertForm): number | null {
  if (form.budget === "custom") return parseBudget(form.customBudget);
  return BUDGET_CREDITS[form.budget];
}

function voicePreferencesFor(form: CreateExpertForm): string | null {
  if (form.voice === "later") return null;
  return buildVoicePreferences(
    { choice: form.voice, customText: form.customVoice },
    VOICE_SAMPLES,
  );
}

export function toCreateRequest(
  form: CreateExpertForm,
  avatarUrl: string,
  attachments: AttachmentDraft[],
): CreateRaisedExpertRequest {
  return {
    name: form.name.trim(),
    role: roleFor(form.category),
    job_title: form.jobTitle.trim() || null,
    color: colorForCategory(form.category),
    avatar_url: avatarUrl || null,
    about: form.about.trim() || null,
    voice_preferences: voicePreferencesFor(form),
    weekly_budget: weeklyBudgetFor(form),
    attachments: toRaiseAttachments(attachments),
  };
}

export function getExpertLimitCode(response: unknown): string | null {
  if (!response || typeof response !== "object" || !("detail" in response)) {
    return null;
  }
  const detail = response.detail;
  if (!detail || typeof detail !== "object" || !("code" in detail)) {
    return null;
  }
  return typeof detail.code === "string" ? detail.code : null;
}
