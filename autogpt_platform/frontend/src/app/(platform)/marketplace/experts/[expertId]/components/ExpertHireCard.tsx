import { Expert } from "@/app/api/__generated__/models/expert";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { creditsToUsdLabel } from "@/lib/credits";
import { trackFunnel } from "@/services/experts/experts-analytics";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { CheckmarkCircle02Icon, Coins01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";
import { useHiring } from "../../../hiring/useHiring";
import { ExpertHireActions } from "./ExpertHireActions";

interface Props {
  expert: Expert;
  firstName: string;
  hiredExpert: Expert | null;
  isLoggedIn: boolean;
  /** Whether it is known if the person has this expert. */
  isReady: boolean;
  isHiring: boolean;
  onHire: () => void;
}

/** The page's call to action, kept in view: sticky beside the content on
 *  wide screens, straight under the hero on phones. It carries the price
 *  terms so the decision and its cost sit together. */
export function ExpertHireCard({
  expert,
  firstName,
  hiredExpert,
  isLoggedIn,
  isReady,
  isHiring,
  onHire,
}: Props) {
  const weeklyBudget = expert.weekly_budget ?? null;
  const workflowCount = expert.workflows.length;
  const words = useExpertsLabels();
  const { stoppedPlan } = useOrgWork();
  // An ended plan is renewed as the same plan, so a hire is still included in it. One
  // that was canceled, or never was, includes nothing.
  const hasPlan = !stoppedPlan || stoppedPlan.state === "ended";
  const hiring = useHiring({
    expert,
    isYours: hiredExpert !== null,
    hireForYou: handleHire,
  });
  const { company, targets } = hiring.hireFor;
  const cap = weeklyBudget ? creditsToUsdLabel(weeklyBudget) : null;
  const drawsOn =
    company && targets.teams.length > 0
      ? `${firstName}'s work draws on ${company.name}'s balance${cap ? `, capped at ${cap} a week for each team` : ""}. A team that had ${firstName} before keeps its old limit. The limit can be changed after hiring.`
      : `${words.drawsOn(firstName)}${cap ? `, capped at ${cap} a week${words.changeLimitLater}` : "."}`;

  function handleHire() {
    trackFunnel("hire_started", {
      template_id: expert.id,
      surface: "expert_page",
    });
    onHire();
  }

  return (
    <aside className="rounded-2xl bg-surface p-5 smooth-shadow-ring-sm">
      {isReady ? (
        <ExpertHireActions
          expert={expert}
          hiredExpert={hiredExpert}
          isLoggedIn={isLoggedIn}
          hiring={hiring}
          isHiring={isHiring}
          onHire={handleHire}
        />
      ) : (
        <Skeleton className="h-9 w-full rounded-pill" />
      )}

      <ul className="mt-5 flex flex-col gap-2.5">
        <Perk icon={CheckmarkCircle02Icon}>No extra cost</Perk>
        <Perk icon={CheckmarkCircle02Icon}>{words.startsPerk}</Perk>
        {workflowCount > 0 ? (
          <Perk icon={CheckmarkCircle02Icon}>
            {`${workflowCount} ${workflowCount === 1 ? "workflow" : "workflows"} installed and ready to run`}
          </Perk>
        ) : null}
        <Perk icon={CheckmarkCircle02Icon}>
          Asks before acting on your behalf
        </Perk>
      </ul>

      {hasPlan ? (
        <div className="mt-5 border-t border-separator pt-4">
          <h2 className="flex items-center gap-2 text-body font-semibold text-foreground-strong">
            <Icon icon={Coins01Icon} size={16} tone="muted" />
            Included with your plan
          </h2>
          <p className="mt-1.5 text-body leading-6 text-foreground-secondary">
            {`Hiring ${firstName} costs nothing extra. ${drawsOn}`}
          </p>
        </div>
      ) : null}
    </aside>
  );
}

function Perk({
  icon,
  children,
}: {
  icon: typeof CheckmarkCircle02Icon;
  children: ReactNode;
}) {
  return (
    <li className="flex items-start gap-2 text-body text-foreground-body">
      <Icon
        icon={icon}
        size={16}
        tone="success"
        className="mt-0.5 shrink-0"
        aria-hidden
      />
      <span>{children}</span>
    </li>
  );
}
