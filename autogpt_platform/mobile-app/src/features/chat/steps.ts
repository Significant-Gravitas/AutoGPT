import {
  BrainIcon,
  BubbleChatIcon,
  Clock01Icon,
  ComputerIcon,
  File01Icon,
  GlobalSearchIcon,
  Link01Icon,
  UserGroupIcon,
  WorkflowSquare01Icon,
  Wrench01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react-native";
import type { DynamicToolUIPart, ToolUIPart, UIMessage } from "ai";

import { desktopStreamLink } from "../computer/helpers";
import { ONBOARDING_TOOL } from "./components/OnboardingCard/helpers";
import {
  parseSetupRequirements,
  type SetupRequest,
} from "./components/SetupCard/helpers";
import {
  parseUIBlocks,
  RENDER_UI_TOOL,
  type UIBlock,
} from "./components/VisualAnswer/helpers";

export type StepPart = ToolUIPart | DynamicToolUIPart;

export type StepKind =
  | "hidden"
  | "file"
  | "web"
  | "routine"
  | "memory"
  | "computer"
  | "connect"
  | "team"
  | "message"
  | "workflow"
  | "other";

export type VisibleStepKind = Exclude<StepKind, "hidden">;

export type StepState = "running" | "done" | "failed";

export interface Step {
  id: string;
  kind: VisibleStepKind;
  label: string;
  state: StepState;
}

export type Block =
  | { kind: "text"; key: string; text: string }
  | { kind: "thinking"; key: string }
  | { kind: "steps"; key: string; steps: Step[] }
  | { kind: "onboarding"; key: string; part: StepPart }
  | { kind: "setup"; key: string; setup: SetupRequest }
  | { kind: "desktop"; key: string; link: string }
  | { kind: "visual"; key: string; blocks: UIBlock[] };

export const stepIcons: Record<VisibleStepKind, IconSvgElement> = {
  file: File01Icon,
  web: GlobalSearchIcon,
  routine: Clock01Icon,
  memory: BrainIcon,
  computer: ComputerIcon,
  connect: Link01Icon,
  team: UserGroupIcon,
  message: BubbleChatIcon,
  workflow: WorkflowSquare01Icon,
  other: Wrench01Icon,
};

const WEB_TOOLS = ["web_search", "web_fetch", "search_docs", "get_doc_page"];

function hasAny(name: string, fragments: string[]) {
  return fragments.some((fragment) => name.includes(fragment));
}

// The SDK's `isToolUIPart`, kept here: `ai` ships ESM only, which jest can't load.
function isToolUIPart(part: UIMessage["parts"][number]): part is StepPart {
  return part.type.startsWith("tool-") || part.type === "dynamic-tool";
}

/** Internal tool name: never render it or put it in an accessibility label. */
export function stepToolName(part: StepPart) {
  return part.type === "dynamic-tool"
    ? part.toolName
    : part.type.slice("tool-".length);
}

export function stepKind(toolName: string): StepKind {
  const name = toolName.toLowerCase();
  if (name === "todowrite") return "hidden";
  if (hasAny(name, ["workspace_file", "folder"])) return "file";
  if (WEB_TOOLS.includes(name) || name.startsWith("browser_")) return "web";
  if (hasAny(name, ["schedule", "routine", "followup"])) return "routine";
  if (name.startsWith("memory_") || name.endsWith("_understanding")) {
    return "memory";
  }
  if (name === "bash_exec" || name === "start_desktop") return "computer";
  if (name === "connect_integration" || name.includes("credential")) {
    return "connect";
  }
  if (hasAny(name, ["expert", "teammate"]) || name === "list_team") {
    return "team";
  }
  if (hasAny(name, ["chat_platform", "session"]) || name === "ask_question") {
    return "message";
  }
  if (hasAny(name, ["agent", "capability", "preset", "trigger", "skill"])) {
    return "workflow";
  }
  return "other";
}

export function stepLabel(part: StepPart) {
  const title =
    typeof part.title === "string" && part.title.trim()
      ? part.title
      : "Working on it";
  return part.state === "output-error" ? `${title} · didn't finish` : title;
}

export function stepState(part: StepPart): StepState {
  if (part.state === "input-streaming" || part.state === "input-available") {
    return "running";
  }
  if (part.state === "output-error") return "failed";
  return "done";
}

/**
 * Splits a message's parts into render blocks. Tool parts separated only by
 * parts that render nothing (step-start, finished reasoning, empty text)
 * share one steps block. The expert onboarding card stands on its own, and
 * so do a result asking the user to connect a service, a live screen and the
 * cards of a visual answer. A visual answer that showed nothing leaves no trace.
 */
export function groupParts(parts: UIMessage["parts"]): Block[] {
  const blocks: Block[] = [];
  let run: Step[] | null = null;

  function closeRun() {
    if (run && run.length > 0) {
      blocks.push({ kind: "steps", key: run[0].id, steps: run });
    }
    run = null;
  }

  parts.forEach((part, index) => {
    if (isToolUIPart(part) && stepToolName(part) === ONBOARDING_TOOL) {
      closeRun();
      blocks.push({ kind: "onboarding", key: part.toolCallId, part });
      return;
    }
    if (isToolUIPart(part) && stepToolName(part) === RENDER_UI_TOOL) {
      const visual =
        part.state === "output-available" ? parseUIBlocks(part.output) : null;
      if (visual) {
        closeRun();
        blocks.push({ kind: "visual", key: part.toolCallId, blocks: visual });
        return;
      }
      if (stepState(part) !== "running") return;
    }
    const desktopLink =
      isToolUIPart(part) && part.state === "output-available"
        ? desktopStreamLink(part.output)
        : null;
    if (isToolUIPart(part) && desktopLink) {
      closeRun();
      blocks.push({ kind: "desktop", key: part.toolCallId, link: desktopLink });
      return;
    }
    const setup =
      isToolUIPart(part) && part.state === "output-available"
        ? parseSetupRequirements(part.output, stepToolName(part))
        : null;
    if (isToolUIPart(part) && setup) {
      closeRun();
      blocks.push({ kind: "setup", key: part.toolCallId, setup });
      return;
    }
    if (isToolUIPart(part)) {
      const kind = stepKind(stepToolName(part));
      run ??= [];
      if (kind === "hidden") return;
      run.push({
        id: part.toolCallId,
        kind,
        label: stepLabel(part),
        state: stepState(part),
      });
      return;
    }
    if (part.type === "text" && part.text.trim()) {
      closeRun();
      blocks.push({ kind: "text", key: `text-${index}`, text: part.text });
      return;
    }
    if (part.type === "reasoning" && part.state === "streaming") {
      closeRun();
      blocks.push({ kind: "thinking", key: `thinking-${index}` });
    }
  });
  closeRun();
  return blocks;
}

export interface LiveTail {
  visibleBlocks: Block[];
  isThinking: boolean;
  activeKind: VisibleStepKind | null;
}

/**
 * While a reply is streaming, collapses any trailing steps and reasoning blocks
 * into one live thinking line rather than stacking a step rail.
 */
export function splitLiveTail(blocks: Block[], isLive: boolean): LiveTail {
  if (!isLive) {
    return {
      visibleBlocks: blocks.filter((block) => block.kind !== "thinking"),
      isThinking: false,
      activeKind: null,
    };
  }
  let cut = blocks.length;
  while (
    cut > 0 &&
    (blocks[cut - 1].kind === "steps" || blocks[cut - 1].kind === "thinking")
  ) {
    cut -= 1;
  }
  if (blocks.length > 0 && cut === blocks.length) {
    return { visibleBlocks: blocks, isThinking: false, activeKind: null };
  }
  return {
    visibleBlocks: blocks.slice(0, cut),
    isThinking: true,
    activeKind: activeStepKind(blocks.slice(cut)),
  };
}

function activeStepKind(blocks: Block[]): VisibleStepKind | null {
  for (let blockIndex = blocks.length - 1; blockIndex >= 0; blockIndex -= 1) {
    const block = blocks[blockIndex];
    if (block.kind !== "steps") continue;
    for (let stepIndex = block.steps.length - 1; stepIndex >= 0; stepIndex -= 1) {
      if (block.steps[stepIndex].state === "running") {
        return block.steps[stepIndex].kind;
      }
    }
  }
  return null;
}
