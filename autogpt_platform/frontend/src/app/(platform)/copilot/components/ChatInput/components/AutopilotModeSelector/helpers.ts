import {
  AlertDiamondIcon,
  SecurityCheckIcon,
  UserCheck01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { AutopilotMode } from "../../../../autopilotModeStore";

interface ModeOption {
  value: AutopilotMode;
  label: string;
  description: string;
  icon: IconSvgElement;
}

const AUTOPILOT_MODE_OPTIONS: ModeOption[] = [
  {
    value: "ask_first",
    label: "Ask first",
    description:
      "Asks before every edit or outside action. Work that stays in its sandbox runs.",
    icon: UserCheck01Icon,
  },
  {
    value: "auto",
    label: "Auto",
    description:
      "Asks before anything leaves the platform, and about edits or commands that look risky.",
    icon: SecurityCheckIcon,
  },
  {
    value: "unsupervised",
    label: "Unsupervised",
    description: "Never asks. Every action runs without your approval.",
    icon: AlertDiamondIcon,
  },
];

// With tasks on, Ask first says what runs without naming the sandbox: only
// reading and work in its own workspace. Everything else asks, starting a
// part of the task or scheduling included (gate/policy.py).
const ASK_FIRST_TASKS_ON =
  "Asks before every edit or outside action. Reading, research and notes in its own workspace run without asking.";

export function modeOptions(tasksOn: boolean): ModeOption[] {
  if (!tasksOn) return AUTOPILOT_MODE_OPTIONS;
  return AUTOPILOT_MODE_OPTIONS.map((option) =>
    option.value === "ask_first"
      ? { ...option, description: ASK_FIRST_TASKS_ON }
      : option,
  );
}

export function getModeOption(mode: AutopilotMode) {
  return (
    AUTOPILOT_MODE_OPTIONS.find((option) => option.value === mode) ??
    AUTOPILOT_MODE_OPTIONS[1]
  );
}

export function isAutopilotMode(value: string): value is AutopilotMode {
  return AUTOPILOT_MODE_OPTIONS.some((option) => option.value === value);
}

export function unsupervisedChatDescription(assistantName: string) {
  return `${assistantName} will not ask before anything in this chat. Edits, commands and actions outside the platform, like sending a message or an email, run without your approval.`;
}
