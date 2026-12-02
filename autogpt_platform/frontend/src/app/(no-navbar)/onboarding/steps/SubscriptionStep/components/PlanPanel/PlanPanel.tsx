import { useGetOnboardingDetectedTools } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import type { DetectedToolView } from "@/app/api/__generated__/models/detectedToolView";
import type { PlanProgress } from "@/app/api/__generated__/models/planProgress";
import type { PlanResponse } from "@/app/api/__generated__/models/planResponse";
import type { SuggestedTask } from "@/app/api/__generated__/models/suggestedTask";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import { useOnboardingWizardStore } from "../../../../store";
import {
  type ConsentMoment,
  getStepTasks,
  getTaskOwner,
  PLAN_STEP_TASKS,
  roleHeard,
} from "./helpers";
import { PlanConsentLine } from "./PlanConsentLine";
import { PlanProgressCard } from "./PlanProgressCard";
import { PlanTaskCard } from "./PlanTaskCard";

export const PLAN_HEADING_ID = "plan-heading";

interface Props {
  plan: PlanResponse | null;
  /** How far the server has got while `plan` is still on its way. */
  progress?: PlanProgress | null;
  moment: ConsentMoment;
  /** The whole card (no paywall). */
  standalone?: boolean;
  /** The plan's heading is the page's title: standalone, or while the
   * trial's own heading is still loading. */
  isPageTitle?: boolean;
  footer?: ReactNode;
}

// Otto's plan: what he heard, the first three tasks and who takes each, and
// when they join. Nothing here is a control; the step's only action is the
// trial (or Continue) beside or below it.
export function PlanPanel({
  plan,
  progress,
  moment,
  standalone = false,
  isPageTitle = standalone,
  footer,
}: Props) {
  return (
    <div
      data-testid="plan-panel"
      className={cn(
        "flex flex-col gap-3.5 bg-surface-muted px-5 pt-6 pb-5 sm:px-7 [@media(max-height:780px)]:gap-2.5 [@media(max-height:780px)]:py-5",
        !standalone && "border-b border-border-base lg:border-r lg:border-b-0",
      )}
    >
      <div className="flex items-center gap-2">
        <AutopilotAvatar size={26} />
        <Text variant="small" weight="medium" as="span" tone="secondary">
          Otto&apos;s plan
        </Text>
      </div>
      <Text
        variant="h4"
        as={isPageTitle ? "h1" : "h2"}
        id={PLAN_HEADING_ID}
        className="text-balance"
      >
        Here&apos;s what your team does first
      </Text>
      {/* Outside the busy skeleton, so the plan landing is announced. */}
      <span className="sr-only" role="status">
        {plan ? "Your plan is ready" : "Otto is writing your plan"}
      </span>
      {plan ? (
        <PlanBody plan={plan} moment={moment} standalone={standalone} />
      ) : (
        <PlanSkeleton progress={progress} />
      )}
      {footer}
    </div>
  );
}

const MAX_FIRST_TASK_TOOL_BADGES = 3;

function selectFirstTaskTools(
  task: SuggestedTask | undefined,
  tools: DetectedToolView[],
): DetectedToolView[] {
  if (!task || tools.length === 0) return [];
  const haystack = `${task.title} ${task.why ?? ""}`.toLowerCase();
  const mentioned: DetectedToolView[] = [];
  const rest: DetectedToolView[] = [];
  for (const tool of tools) {
    const name = tool.display_name.toLowerCase();
    const slug = tool.slug.toLowerCase();
    if (haystack.includes(name) || haystack.includes(slug)) {
      mentioned.push(tool);
    } else {
      rest.push(tool);
    }
  }
  return [...mentioned, ...rest].slice(0, MAX_FIRST_TASK_TOOL_BADGES);
}

function PlanBody({
  plan,
  moment,
  standalone,
}: {
  plan: PlanResponse;
  moment: ConsentMoment;
  standalone: boolean;
}) {
  const role = useOnboardingWizardStore((s) => s.role);
  const detectedToolsQuery = useGetOnboardingDetectedTools({
    query: {
      staleTime: 60_000,
      retry: false,
      select: (response) =>
        response.status === 200 ? response.data.tools : [],
    },
  });
  const tasks = getStepTasks(plan);
  const firstTaskTools = selectFirstTaskTools(
    tasks[0],
    detectedToolsQuery.data ?? [],
  );
  const team = plan.team ?? [];
  const heard = plan.source === "llm" ? plan.heard : null;
  const connectCaption = standalone
    ? "Connects on the next step"
    : "Connects after trial starts";
  return (
    <>
      <HeardCard
        label={heard ? "What I heard" : "Based on your role"}
        text={heard ?? roleHeard({ role, skippedDump: plan.skipped_dump })}
      />
      <ul aria-label="Your first tasks" className="flex flex-col gap-2">
        {tasks.map((task, index) => (
          <PlanTaskCard
            key={task.id}
            task={task}
            owner={getTaskOwner(task, team)}
            isFirst={index === 0}
            detectedTools={index === 0 ? firstTaskTools : undefined}
            connectCaption={index === 0 ? connectCaption : undefined}
          />
        ))}
      </ul>
      <PlanConsentLine team={team} moment={moment} />
    </>
  );
}

function HeardCard({ label, text }: { label: string; text: string }) {
  return (
    <div className="rounded-2xl border border-border-base bg-surface px-3.5 py-2.5">
      <Text variant="eyebrow" as="p" className="mb-1">
        {label}
      </Text>
      <Text variant="body" as="p" tone="secondary" className="text-pretty">
        {text}
      </Text>
    </div>
  );
}

// Sized like the plan it stands in for, so the card does not jump when the
// plan lands: the heard card (here, what the server is doing), three task
// cards, then the consent line.
function PlanSkeleton({ progress }: { progress?: PlanProgress | null }) {
  return (
    <div
      data-testid="plan-panel-pending"
      className="flex flex-col gap-3.5 [@media(max-height:780px)]:gap-2.5"
      aria-busy
    >
      {/* Only what the server reports: a skip that has not landed yet
          would otherwise read as a brain dump being turned into tasks. */}
      {progress ? (
        <PlanProgressCard progress={progress} />
      ) : (
        <Skeleton className="h-[5.375rem] rounded-2xl" />
      )}
      <div className="flex flex-col gap-2">
        {Array.from({ length: PLAN_STEP_TASKS }, (_, index) => (
          <Skeleton key={index} className="h-[6.75rem] rounded-2xl" />
        ))}
      </div>
      <Skeleton className="h-8 w-4/5 rounded-lg" />
    </div>
  );
}
