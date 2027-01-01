import type { DetectedToolView } from "@/app/api/__generated__/models/detectedToolView";
import type { RecommendedExpert } from "@/app/api/__generated__/models/recommendedExpert";
import type { SuggestedTask } from "@/app/api/__generated__/models/suggestedTask";
import { Text } from "@/components/atoms/Text/Text";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { integrationIconSrc } from "@/components/molecules/IntegrationLogo/helpers";
import { cn } from "@/lib/utils";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import { useExpertsLabels } from "@/services/experts/experts-label";
import Image from "next/image";
import { useState } from "react";

const AVATAR_SIZE = 36;

interface Props {
  task: SuggestedTask;
  owner: RecommendedExpert | null;
  isFirst: boolean;
  detectedTools?: DetectedToolView[];
  connectCaption?: string;
}

// One task as the plan step shows it: read-only, with who takes it.
export function PlanTaskCard({
  task,
  owner,
  isFirst,
  detectedTools,
  connectCaption,
}: Props) {
  const tools = detectedTools ?? [];
  return (
    <li
      className={cn(
        "grid grid-cols-[2.25rem_minmax(0,1fr)] items-start gap-3 rounded-2xl border bg-surface px-3.5 py-3 [@media(max-height:780px)]:py-2.5",
        isFirst
          ? "border-brand/30 ring-2 ring-accent-surface"
          : "border-border-base",
      )}
    >
      {owner ? (
        <ExpertAvatar
          name={owner.name}
          avatarUrl={owner.avatar_url ?? null}
          size={AVATAR_SIZE}
        />
      ) : (
        <AutopilotAvatar size={AVATAR_SIZE} />
      )}
      <div className="flex min-w-0 flex-col items-start">
        {isFirst ? (
          <span className="mb-1.5 rounded-pill bg-accent-surface px-2 py-0.5 text-caption-sm font-semibold tracking-eyebrow text-accent-strong uppercase">
            Start here
          </span>
        ) : null}
        <Text variant="body" weight="medium" as="span" className="text-pretty">
          {task.title}
        </Text>
        {task.why ? (
          <Text variant="small" as="span" tone="muted" className="mt-0.5">
            {task.why}
          </Text>
        ) : null}
        <OwnerLine owner={owner} />
        {tools.length > 0 ? (
          <div
            data-testid="plan-task-detected-tools"
            className="mt-2 flex flex-wrap items-center gap-1.5"
          >
            {tools.map((tool) => (
              <ReadOnlyToolBadge key={tool.slug} tool={tool} />
            ))}
            {connectCaption ? (
              <Text variant="caption-sm" as="span" tone="muted">
                {`· ${connectCaption}`}
              </Text>
            ) : null}
          </div>
        ) : null}
      </div>
    </li>
  );
}

function ReadOnlyToolBadge({ tool }: { tool: DetectedToolView }) {
  const src = integrationIconSrc(tool.provider_id ?? tool.slug);
  const [brokenSrc, setBrokenSrc] = useState<string | null>(null);
  const broken = !src || brokenSrc === src;

  return (
    <span className="inline-flex h-5 items-center gap-1 rounded-pill border border-border-base bg-surface-muted px-2 text-caption-sm text-foreground-secondary">
      {broken ? (
        <span
          aria-hidden
          className="flex size-3 shrink-0 items-center justify-center rounded-sm bg-surface-hover text-tiny font-semibold text-foreground-secondary uppercase"
        >
          {tool.display_name.charAt(0)}
        </span>
      ) : (
        <Image
          src={src}
          alt=""
          width={12}
          height={12}
          loading="lazy"
          className="size-3 shrink-0 object-contain"
          onError={() => setBrokenSrc(src)}
        />
      )}
      <span>{tool.display_name}</span>
    </span>
  );
}

function OwnerLine({ owner }: { owner: RecommendedExpert | null }) {
  const expertsLabels = useExpertsLabels();
  if (!owner)
    return (
      // Text has no accent tone, so the role classes go on the span.
      <span className="mt-1.5 font-sans text-caption text-accent-strong">
        Otto handles this one
      </span>
    );
  return (
    <Text variant="small" as="span" tone="secondary" className="mt-1.5">
      <span className="font-medium text-foreground-strong">{owner.name}</span>,{" "}
      {getExpertTitle(owner.job_title, owner.role)}{" "}
      <span className="text-foreground-subtle">
        · {expertsLabels.joins.one}
      </span>
    </Text>
  );
}
