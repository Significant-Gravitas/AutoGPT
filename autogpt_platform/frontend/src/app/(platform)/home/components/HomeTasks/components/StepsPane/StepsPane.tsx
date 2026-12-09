import {
  AlertCircleIcon,
  CircleIcon,
  Clock01Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import type { Tone } from "@/components/styles/tones";
import { cn } from "@/lib/utils";
import { TaskStatusDot } from "@/app/(platform)/copilot/components/ChatTasks/components/TaskStatusDot/TaskStatusDot";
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

interface StepLook {
  /** No icon: the still dark dot of work going on. */
  icon: IconSvgElement | null;
  iconTone: Tone;
  tone: Tone;
  label: string;
}

// The chat's step words (StepRow), held still: Home never shows a turn
// running. The step in progress is a dark dot, never brand (part 5.3). The
// name stays readable on a to-do (WCAG 1.4.3: `muted` measures 3.6:1 on the
// pane, `secondary` passes).
const STEP_LOOK: Record<HomeTaskStepState, StepLook> = {
  done: { icon: Tick02Icon, iconTone: "success", tone: "body", label: "Done" },
  doing: {
    icon: null,
    iconTone: "primary",
    tone: "primary",
    label: "In progress",
  },
  failed: {
    icon: AlertCircleIcon,
    iconTone: "error",
    tone: "primary",
    label: "Failed",
  },
  todo: {
    icon: CircleIcon,
    iconTone: "subtle",
    tone: "secondary",
    label: "To do",
  },
};

const WAITING_LOOK: StepLook = {
  icon: Clock01Icon,
  iconTone: "warning",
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
      {look.icon ? (
        <Icon
          icon={look.icon}
          size={14}
          tone={look.iconTone}
          className="mt-[5px] shrink-0"
          aria-hidden
        />
      ) : (
        <span className="mt-[5px] flex size-3.5 shrink-0 items-center justify-center">
          <TaskStatusDot tone="working" place="line" />
        </span>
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
