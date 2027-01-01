"use client";

import { useChatExpertsLabels } from "@/app/(platform)/copilot/useChatExpertsLabels";
import { useGetExpert } from "@/services/experts/scoped-queries";
import { okData } from "@/app/api/helpers";
import { swatchClassFor } from "@/app/(platform)/raise/components/ColorStep/helpers";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { cn } from "@/lib/utils";
import type { ExpertArtifact } from "../../../store";
import { useCardExpertTitle } from "../../ToolChain/useCardExpertTitle";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  expert: ExpertArtifact;
}

interface SectionProps {
  title: string;
  text: string;
}

// Same section labels as the team page's soul editor (SoulDrawer), so the
// charter reads the same here as where it gets edited.
const LABEL =
  "mb-1.5 text-caption font-medium uppercase tracking-caps text-foreground-body";

function Section({ title, text }: SectionProps) {
  return (
    <section>
      <div className={LABEL}>{title}</div>
      <p className="text-body leading-relaxed whitespace-pre-line text-foreground-secondary">
        {text}
      </p>
    </section>
  );
}

const KIND_LABELS: Record<NonNullable<ExpertArtifact["kind"]>, string> = {
  hire: "Hired from the roster",
  raise: "Raised from a charter",
  update: "Charter update",
};

/** Messages saved before the applied response carried the charter only
 *  hold the summary — for those, the expert record itself fills the gaps. */
function useCharterFallback(artifact: ExpertArtifact): ExpertArtifact {
  const missing = !!artifact.id && !artifact.about && !artifact.boundaries;
  const query = useGetExpert(artifact.id ?? "", {
    query: { select: (res) => okData(res) ?? null, enabled: missing },
  });
  const record = missing ? query.data : null;
  if (!record) return artifact;
  return {
    ...artifact,
    role: artifact.role ?? record.role,
    jobTitle: artifact.jobTitle ?? record.job_title ?? null,
    tagline: artifact.tagline ?? record.tagline ?? null,
    about: record.identity || null,
    boundaries: record.boundaries || null,
    voicePreferences:
      artifact.voicePreferences ?? (record.voice_preferences || null),
    weeklyBudget: artifact.weeklyBudget ?? record.weekly_budget ?? null,
    avatarUrl: artifact.avatarUrl ?? record.avatar_url ?? null,
    color: artifact.color ?? (record.color || null),
  };
}

/** The whole charter of a proposed or newly created expert — the card in
 *  the chat shows one line, this is everything the model wrote for them. */
export function ExpertArtifactContent({ expert: artifact }: Props) {
  const expert = useCharterFallback(artifact);
  const { isHired } = useChatExpertsLabels();
  // Resolved here, not when Details opened, so the panel follows the card
  // when the roster answers after it opened.
  const title = useCardExpertTitle({
    id: expert.id,
    role: expert.role,
    job_title: expert.jobTitle,
  });
  const status = expert.applied ? isHired : "Proposed — nothing created yet";

  return (
    <div className="flex flex-1 flex-col gap-6 overflow-y-auto p-5">
      <div className="flex items-center gap-3">
        <ExpertAvatar
          name={expert.name}
          avatarUrl={expert.avatarUrl}
          color={expert.color}
          size={48}
        />
        <div className="min-w-0">
          <Text
            variant="large"
            weight="semibold"
            leading="6"
            tone="primary"
            className="truncate"
          >
            {expert.name}
          </Text>
          {title && (
            <Text variant="body" leading="5" tone="muted" className="truncate">
              {title}
            </Text>
          )}
        </div>
      </div>
      {expert.tagline && (
        <p className="text-body leading-relaxed text-foreground-body">
          {expert.tagline}
        </p>
      )}
      <Section title="Status" text={status} />
      {expert.kind && <Section title="Kind" text={KIND_LABELS[expert.kind]} />}
      {expert.about && (
        <Section title="Identity and personality" text={expert.about} />
      )}
      {expert.voicePreferences && (
        <Section title="Voice" text={expert.voicePreferences} />
      )}
      {expert.boundaries && (
        <Section title="Boundaries" text={expert.boundaries} />
      )}
      <Section
        title="Weekly budget"
        text={
          expert.weeklyBudget === null
            ? "Default"
            : `${expert.weeklyBudget} credits`
        }
      />
      {expert.color && swatchClassFor(expert.color) && (
        <section>
          <div className={LABEL}>Accent</div>
          <div className="flex items-center gap-2 text-body text-foreground-secondary">
            <span
              aria-hidden="true"
              className={cn(
                "size-4 rounded-full",
                swatchClassFor(expert.color),
              )}
            />
            {expert.color}
          </div>
        </section>
      )}
      {expert.id && <Section title="Expert ID" text={expert.id} />}
    </div>
  );
}
