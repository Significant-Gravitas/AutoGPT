import { useIsKeptByAdmins } from "@/components/contextual/TeamPicker/useIsKeptByAdmins";
import { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  Alert01Icon,
  Calendar03Icon,
  FlashIcon,
  PlayIcon,
} from "@hugeicons/core-free-icons";
import { useRouter } from "next/navigation";
import { workflowNeedsSetup } from "../../helpers";
import { getWorkflowCredentialProviders } from "./WorkflowCredentialStack";

export const NOT_LOADED =
  "We couldn't load this workflow from your library, so you can't run it from here.";

const STATUS = {
  "needs-setup": {
    label: "Needs setup",
    className: "bg-warning-surface text-warning-foreground",
    icon: Alert01Icon,
    iconClassName: "bg-warning-surface text-warning-foreground",
  },
  scheduled: {
    label: "Scheduled",
    className: "bg-surface text-foreground-body",
    icon: Calendar03Icon,
    iconClassName: "bg-accent-surface text-brand",
  },
  trigger: {
    label: "Triggered",
    className: "bg-surface text-foreground-body",
    icon: FlashIcon,
    iconClassName: "bg-info-surface text-sky-foreground",
  },
  manual: {
    label: "Manual",
    className: "bg-surface text-foreground-tertiary",
    icon: PlayIcon,
    iconClassName: "bg-surface-hover text-foreground-tertiary",
  },
} as const;

// A workflow's name can come from its marketplace publisher, so the prompt
// names the workflow by ID only.
function buildChatPrompt(workflow: ExpertWorkflowRef) {
  const libraryID = workflow.library_agent_id ?? workflow.graph_id;
  if (!libraryID) {
    return `Tell me about the workflow with expert workflow ID ${workflow.id} and how you use it.`;
  }
  return `Tell me about the workflow with library workflow ID ${libraryID} and how you use it. Use find_library_agent with this exact agent_id to look it up.`;
}

interface Args {
  workflow: ExpertWorkflowRef;
  libraryAgent: LibraryAgent | undefined;
  isLibraryLoaded: boolean;
  expertId?: string;
}

export function useExpertWorkflowCard({
  workflow,
  libraryAgent,
  isLibraryLoaded,
  expertId,
}: Args) {
  const router = useRouter();
  const isLookInside = useIsKeptByAdmins(libraryAgent);
  const name = workflow.name ?? "Unnamed workflow";
  const needsSetup = workflowNeedsSetup(workflow);
  const libraryHref = workflow.library_agent_id
    ? `/library/agents/${workflow.library_agent_id}`
    : null;
  const chatPrompt = buildChatPrompt(workflow);

  function openRun(execution: GraphExecutionMeta) {
    router.push(`${libraryHref}?activeTab=runs&activeItem=${execution.id}`);
  }

  function openTriggers() {
    router.push(`${libraryHref}?activeTab=triggers`);
  }

  const isTriggerWorkflow =
    Boolean(libraryAgent?.trigger_setup_info) ||
    (workflow.chain ?? []).some((item) => item.kind === "trigger");
  const statusKind = needsSetup
    ? "needs-setup"
    : workflow.schedule_cron
      ? "scheduled"
      : isTriggerWorkflow
        ? "trigger"
        : "manual";

  return {
    name,
    needsSetup,
    isLeftOut:
      isLibraryLoaded && Boolean(workflow.library_agent_id) && !libraryAgent,
    runCount: libraryAgent?.execution_count,
    isTriggerWorkflow,
    status: STATUS[statusKind],
    credentialProviders: getWorkflowCredentialProviders(
      libraryAgent,
      workflow.chain ?? [],
    ),
    libraryHref,
    builderHref: workflow.graph_id
      ? `/build?flowID=${workflow.graph_id}`
      : null,
    isLookInside,
    chatPrompt,
    chatHref: `/home${expertId ? `?expertId=${expertId}` : ""}#prompt=${encodeURIComponent(chatPrompt)}`,
    openRun,
    openTriggers,
  };
}
