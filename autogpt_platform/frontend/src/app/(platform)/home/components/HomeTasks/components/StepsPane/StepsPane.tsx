import {
  AlertCircleIcon,
  CircleIcon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { Tone } from "@/components/styles/tones";
import { cn } from "@/lib/utils";
import {
  TaskStatusDot,
  type TaskStatusTone,
} from "@/app/(platform)/copilot/components/ChatTasks/components/TaskStatusDot/TaskStatusDot";
import type { HomeTaskStep, HomeTaskStepState } from "../../types";
import { PaneNote, PaneTitle } from "../PreviewPane/PreviewPaper";
import { getStepWindow } from "./helpers";

interface Props {
  /** None where a button already names the steps ("What I did"). */
  title?: string;
  steps: HomeTaskStep[];
  note?: string;
  /** A plan not started yet: every step reads at full strength. */
  plan?: boolean;
  /** The card waits on the person: the step in progress is held by them. */
  waiting?: boolean;
  /** The title's level under its card's question. */
  titleAs?: "h4" | "h5";
}

/** An icon in its tone, or a status dot for a step that is going on or
 *  held by the person. */
type StepMark = { icon: IconSvgElement; tone: Tone } | { dot: TaskStatusTone };

interface StepLook {
  mark: StepMark;
  tone: Tone;
  label: string;
}

// The chat's step words (StepRow), held still: Home never shows a turn
// running. The step in progress is the still action dot, never brand (part
// 5.3), and a step held by the person is the warning dot (part 5.4). The
// name stays readable on a to-do (WCAG 1.4.3: `muted` measures 3.6:1 on the
// pane, `secondary` passes).
const STEP_LOOK: Record<HomeTaskStepState, StepLook> = {
  done: {
    mark: { icon: Tick02Icon, tone: "success" },
    tone: "body",
    label: "Done",
  },
  doing: { mark: { dot: "working" }, tone: "primary", label: "In progress" },
  failed: {
    mark: { icon: AlertCircleIcon, tone: "error" },
    tone: "primary",
    label: "Failed",
  },
  todo: {
    mark: { icon: CircleIcon, tone: "subtle" },
    tone: "secondary",
    label: "To do",
  },
};

const WAITING_LOOK: StepLook = {
  mark: { dot: "needs_you" },
  tone: "primary",
  label: "Waiting on you",
};

/** The Expert's own to-do list, with the step that stopped marked. */
export function StepsPane({
  title,
  steps,
  note,
  plan = false,
  waiting = false,
  titleAs,
}: Props) {
  const view = getStepWindow(steps);
  return (
    <div className="flex flex-col">
      {title ? <PaneTitle as={titleAs}>{title}</PaneTitle> : null}
      {steps.length === 0 ? (
        <Text
          variant="body-md"
          tone="secondary"
          className={cn(title && "mt-2")}
        >
          No to-do list for this task yet.
        </Text>
      ) : (
        <ul className={cn("flex flex-col gap-2.5", title && "mt-2")}>
          {view.doneBefore > 0 ? (
            <StepCount>{`${view.doneBefore} earlier steps done`}</StepCount>
          ) : null}
          {view.steps.map((step, index) => (
            <StepRow
              key={`${index}-${step.name}`}
              step={step}
              plan={plan}
              waiting={waiting}
            />
          ))}
          {view.after > 0 ? (
            <StepCount>{`${view.after} more steps after these`}</StepCount>
          ) : null}
        </ul>
      )}
      <PaneNote>{note}</PaneNote>
    </div>
  );
}

function StepRow({
  step,
  plan,
  waiting,
}: {
  step: HomeTaskStep;
  plan: boolean;
  waiting: boolean;
}) {
  const look =
    waiting && step.state === "doing" ? WAITING_LOOK : STEP_LOOK[step.state];
  return (
    <li className="flex gap-2.5">
      {"dot" in look.mark ? (
        <span className="mt-[5px] flex size-3.5 shrink-0 items-center justify-center">
          <TaskStatusDot tone={look.mark.dot} place="line" />
        </span>
      ) : (
        <Icon
          icon={look.mark.icon}
          size={14}
          tone={look.mark.tone}
          className="mt-[5px] shrink-0"
          aria-hidden
        />
      )}
      <Text
        as="span"
        variant="body-md"
        tone={plan ? "body" : look.tone}
        className="min-w-0 break-words"
      >
        {step.name}
        {plan ? null : <span className="sr-only">{`, ${look.label}`}</span>}
      </Text>
    </li>
  );
}

function StepCount({ children }: { children: string }) {
  return (
    <li className="pl-6">
      <Text as="span" variant="body-sm" tone="secondary">
        {children}
      </Text>
    </li>
  );
}
