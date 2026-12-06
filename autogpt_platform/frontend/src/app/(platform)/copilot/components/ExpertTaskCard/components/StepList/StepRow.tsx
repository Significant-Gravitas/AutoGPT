import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { ease } from "@/components/styles/motion";
import { AlertCircleIcon, CircleIcon } from "@hugeicons/core-free-icons";
import { AnimatePresence, motion } from "framer-motion";
import { ICON_ENTER, ICON_EXIT } from "../../../TaskProgressBar/animations";
import { StatusIcon } from "../../../TaskProgressBar/components/StatusIcon/StatusIcon";
import type { ExpertTaskStep } from "../../helpers";

interface Props {
  step: ExpertTaskStep;
  /** No turn runs: a step in progress waits, so it does not spin. */
  still?: boolean;
  reduceMotion: boolean;
}

const SPOKEN_STATE: Record<ExpertTaskStep["state"], string> = {
  done: "Done",
  doing: "In progress",
  failed: "Failed",
  todo: "To do",
};

const PROGRESS_STATUS = {
  done: "completed",
  doing: "in_progress",
  todo: "pending",
} as const;

function StepIcon({
  state,
  still,
}: {
  state: ExpertTaskStep["state"];
  still: boolean;
}) {
  if (state === "failed") {
    return <Icon icon={AlertCircleIcon} size={14} tone="error" />;
  }
  if (state === "doing" && still) {
    return <Icon icon={CircleIcon} size={14} tone="brand" />;
  }
  return <StatusIcon status={PROGRESS_STATUS[state]} />;
}

/** One to-do. A tick swaps its icon through a short blur; with reduced
 *  motion it just changes. */
export function StepRow({ step, still = false, reduceMotion }: Props) {
  return (
    <li
      data-state={step.state}
      className="flex items-start gap-2.5"
      data-testid="expert-task-step"
    >
      <span aria-hidden="true" className="mt-1 flex size-3.5 shrink-0">
        <AnimatePresence mode="wait" initial={false}>
          <motion.span
            key={step.state}
            className="flex"
            initial={reduceMotion ? false : { opacity: 0, filter: "blur(4px)" }}
            animate={{ opacity: 1, filter: "blur(0px)" }}
            exit={
              reduceMotion
                ? { opacity: 0, transition: { duration: 0 } }
                : {
                    opacity: 0,
                    filter: "blur(4px)",
                    transition: { duration: ICON_EXIT, ease: ease.out },
                  }
            }
            transition={{
              duration: reduceMotion ? 0 : ICON_ENTER,
              ease: ease.out,
            }}
          >
            <StepIcon state={step.state} still={still} />
          </motion.span>
        </AnimatePresence>
      </span>
      <Text
        as="span"
        variant="body"
        weight={step.state === "doing" ? "medium" : "normal"}
        tone={
          step.state === "todo"
            ? "secondary"
            : step.state === "doing"
              ? "primary"
              : "body"
        }
        className="min-w-0 flex-1 break-words"
      >
        <span className="sr-only">{SPOKEN_STATE[step.state]}: </span>
        {step.name}
      </Text>
    </li>
  );
}
