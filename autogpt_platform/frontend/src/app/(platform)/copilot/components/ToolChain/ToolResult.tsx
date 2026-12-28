"use client";

import type { SetupRequirementsResponse } from "@/app/api/__generated__/models/setupRequirementsResponse";
import { HeldCallDetail } from "./HeldCallRowParts";
import { heldShowsOwnCall } from "./heldRow";
import { useContext } from "react";
import { getLibraryAgentHref } from "@/services/org-team/builder";
import { useCopilotTenantScope } from "../../CopilotTenantScopeContext";
import { PendingQuestionsContext } from "../QuestionDock/PendingQuestionsContext";
import { QuestionsForm } from "../QuestionDock/QuestionDock";
import { SetupRequirementsCard } from "../SetupRequirementsCard/SetupRequirementsCard";
import { MCPSetupCard } from "../MCPSetupCard/MCPSetupCard";
import { desktopStreamRenderer } from "@/components/contextual/OutputRenderers/renderers/DesktopStreamRenderer";
import { DesktopStreamCard } from "./DesktopStreamCard";
import {
  AgentListCard,
  AgentPreviewCard,
  AgentSavedCard,
  SubSessionCard,
} from "./AgentCards";
import { BlockListCard, BlockOutputCard } from "./BlockCards";
import { capabilityTargetRow } from "./capabilityRow";
import { ConsultVerdictCard } from "./ConsultCard";
import { ExecutionCard } from "./ExecutionCard";
import { FileDiff } from "./FileDiff";
import { SkillLoadedCard } from "./SkillLoadedCard";
import { isDiffText } from "./fileDiffHelpers";
import type { ChainRow } from "./helpers";
import {
  FixResultCard,
  PlanSteps,
  QuestionsCard,
  SkillCard,
  SuggestedGoalCard,
  TriggerSetupCard,
  ValidationCard,
} from "./InfoCards";
import { extractClarifyingQuestions } from "../../helpers/clarifying-questions";
import {
  DocsList,
  FeatureRequestList,
  FileList,
  FolderList,
  ScheduleCreatedCard,
  ScheduleList,
} from "./ListCards";
import {
  CARD,
  ChipList,
  HALF,
  LinkCard,
  StatCard,
  StatusCard,
  StatusPill,
} from "./ResultCards";
import {
  appLink,
  asItems,
  asObject,
  dictToOutputItems,
  humanizeKey,
  isBlankOutput,
  isEmptyResult,
  isWebhookIngressUrl,
  NOTHING_FOUND,
  scheduleDetail,
  scheduleFromRunOutput,
  str,
  stripBaseFields,
} from "./resultHelpers";
import { SubSessionPendingCard } from "./SubSessionLive";
import { builtInCategory } from "./cardWords";
import {
  subWorkKind,
  TOOL_AGENT,
  TOOL_TASK,
  TOOL_TASK_OUTPUT,
} from "../GenericTool/helpers";
import { subWorkBody } from "../GenericTool/subWorkWords";
import { ChatCopyContext } from "../ChatMessagesContainer/ChatCopyContext";
import { hasNoStepsBody } from "./stepsWords";
import {
  FileCard,
  KeyValueList,
  OutputList,
  SearchResults,
  Terminal,
  TodoList,
} from "./ToolResultViews";
import { Text } from "@/components/atoms/Text/Text";

const BOOLEAN_LABELS: Record<string, string> = {
  ok: "Done",
  success: "Done",
};

function shapeCard(obj: Record<string, unknown>) {
  const entries = Object.entries(obj);
  if (entries.length !== 1) return null;
  const [key, value] = entries[0];

  if (typeof value === "boolean")
    return (
      <StatusCard ok={value} label={BOOLEAN_LABELS[key] ?? humanizeKey(key)} />
    );

  if (typeof value === "number")
    return <StatCard value={value} label={humanizeKey(key).toLowerCase()} />;

  if (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every((item) => typeof item === "string")
  )
    return <ChipList label={humanizeKey(key)} items={value as string[]} />;

  if (key === "status" && typeof value === "string")
    return (
      <div className={`${CARD} ${HALF} flex items-center gap-2 p-2.5`}>
        <Text variant="small" leading="4" as="span" tone="subtle">
          Status
        </Text>
        <span className="ml-auto">
          <StatusPill status={value} />
        </span>
      </div>
    );

  return null;
}

function linkCard(
  output: Record<string, unknown>,
  input: Record<string, unknown> | null,
) {
  const url =
    str(output, "url", "ingress_url", "link", "webhook_url", "issue_url") ??
    (input ? str(input, "url", "server_url") : null);
  if (!url || !/^https?:\/\//.test(url)) return null;

  const { status, status_code, bytes, content_length } = output;
  const size =
    typeof bytes === "number"
      ? bytes
      : typeof content_length === "number"
        ? content_length
        : null;
  const code =
    typeof status === "number"
      ? status
      : typeof status_code === "number"
        ? status_code
        : null;
  const meta =
    size !== null
      ? `${(size / 1024).toFixed(1)} KB`
      : code !== null
        ? String(code)
        : undefined;

  return (
    <LinkCard
      url={url}
      title={str(output, "title", "issue_title") ?? undefined}
      meta={meta}
      secret={
        isWebhookIngressUrl(url) ||
        url === str(output, "webhook_url", "ingress_url")
      }
    />
  );
}

function chipStrings(value: unknown, key: string): string[] | null {
  const items = asItems(value);
  if (!items) return null;
  const labels = items
    .map((item) => str(item, key))
    .filter((label): label is string => !!label);
  return labels.length > 0 ? labels : null;
}

/** The live desktop is the whole point of start_desktop: embed the stream
 *  instead of letting the payload fall through to a truncated key/value
 *  dump. The same renderer serves block outputs and attachments, and the
 *  card is what tells the side panel a desktop exists. */
function desktopCard(output: Record<string, unknown>, readOnly: boolean) {
  const stream = output.desktop_stream;
  if (!stream || !desktopStreamRenderer.canRender(stream)) return null;
  return <DesktopStreamCard stream={stream} readOnly={readOnly} />;
}

const SDK_HELPER_TOOLS = new Set([TOOL_AGENT, TOOL_TASK, TOOL_TASK_OUTPUT]);

const CAPABILITY_RUN_TOOLS = new Set([
  "run_capability",
  "resume_capability",
  "describe_capability",
]);

function isMcpCapabilityRow(
  row: ChainRow,
  output: Record<string, unknown>,
): boolean {
  if (!row.tool || !CAPABILITY_RUN_TOOLS.has(row.tool)) return false;
  const input = asObject(row.input);
  const id = (input && str(input, "id")) ?? "";
  return (
    id.startsWith("mcp:") || id.startsWith("https://") || "server_url" in output
  );
}

function capabilityAsBlockItem(
  item: Record<string, unknown>,
  tasksOn: boolean,
): Record<string, unknown> {
  return {
    ...item,
    description: item.purpose,
    categories: [
      item.kind === "mcp_server"
        ? "integration"
        : item.class === "primitive"
          ? builtInCategory(tasksOn)
          : String(item.kind ?? ""),
    ],
  };
}

function setupRequirementsCard(row: ChainRow, output: Record<string, unknown>) {
  const setupInfo = asObject(output.setup_info);
  if (!setupInfo) return null;
  const setupOutput = output as unknown as SetupRequirementsResponse;

  if (row.tool === "run_mcp_tool" || isMcpCapabilityRow(row, output)) {
    return (
      <MCPSetupCard
        output={setupOutput}
        retryInstruction="I've connected the integration. Please retry the same call."
      />
    );
  }

  if (row.tool === "setup_agent_webhook_trigger") {
    return (
      <SetupRequirementsCard
        output={setupOutput}
        inputsMode="trigger"
        credentialsLabel="Account"
      />
    );
  }

  if (row.tool === "run_agent" || row.tool === "schedule_agent") {
    return <SetupRequirementsCard output={setupOutput} inputsMode="preview" />;
  }

  return (
    <SetupRequirementsCard
      output={setupOutput}
      credentialsLabel={
        row.tool === "connect_integration"
          ? `${str(setupInfo, "agent_name") ?? "Integration"} credentials`
          : undefined
      }
      retryInstruction={
        row.tool === "connect_integration"
          ? "I've connected my account. Please continue."
          : undefined
      }
    />
  );
}

/** Every tool with a card of its own. toolCard's switch is typed against
 *  this list, so a new case cannot land without joining it — and the
 *  chat-surface parity test renders each entry on every chat, not just the
 *  main one. */
export const TOOL_CARD_TOOLS = [
  "run_agent",
  "schedule_agent",
  "view_agent_output",
  "create_agent",
  "customize_agent",
  "edit_agent",
  "run_sub_session",
  "get_sub_session_result",
  "delegate_to_expert",
  "handoff_to_expert",
  "consult_teammate",
  "find_agent",
  "find_library_agent",
  "find_block",
  "find_capability",
  "run_block",
  "continue_run_block",
  "describe_capability",
  "run_capability",
  "resume_capability",
  "connect_integration",
  "decompose_goal",
  "validate_agent_graph",
  "fix_agent_graph",
  "ask_question",
  "list_schedules",
  "schedule_followup",
  "list_folders",
  "create_folder",
  "update_folder",
  "move_folder",
  "list_workspace_files",
  "search_docs",
  "get_doc_page",
  "setup_agent_webhook_trigger",
  "search_feature_requests",
  "create_feature_request",
  "run_mcp_tool",
  "store_skill",
  "read_skill",
  "delete_skill",
  "list_skills",
  "list_chat_platform_channels",
  "web_search",
  "bash_exec",
  "start_desktop",
  "TodoWrite",
  "read_workspace_file",
  "write_workspace_file",
  "delete_workspace_file",
  "Read",
  "Write",
] as const;

type ToolCardTool = (typeof TOOL_CARD_TOOLS)[number];

function cardTool(tool: string | undefined): ToolCardTool | undefined {
  return TOOL_CARD_TOOLS.find((name) => name === tool);
}

function toolCard(
  row: ChainRow,
  output: Record<string, unknown> | null,
  readOnly: boolean,
  tasksOn: boolean,
  organizationId: string | null,
  teamId: string | null,
) {
  const input = asObject(row.input);

  if (output) {
    const setupCard = setupRequirementsCard(row, output);
    if (setupCard) return setupCard;
    const questions = asItems(output.questions);
    if (questions) return <QuestionsCard questions={questions} />;
  }

  switch (cardTool(row.tool)) {
    case "run_agent":
    case "schedule_agent": {
      const schedule = output && scheduleFromRunOutput(output, input);
      if (schedule) {
        return (
          <ScheduleCreatedCard
            title={schedule.name}
            detail={scheduleDetail(schedule)}
            nextRunTime={schedule.nextRunTime}
            recurring
            href={schedule.href}
          />
        );
      }
      const name =
        (output && str(output, "graph_name", "agent_name")) ??
        (input ? str(input, "username_agent_slug", "agent_name") : null);
      if (output && name && str(output, "execution_id")) {
        const graphID = str(output, "graph_id");
        const executionID = str(output, "execution_id");
        return (
          <ExecutionCard
            name={name}
            status={str(output, "status") ?? undefined}
            run={
              row.tool === "run_agent" && graphID && executionID
                ? { graphID, executionID }
                : undefined
            }
            href={
              appLink(str(output, "library_agent_link")) ??
              (graphID && executionID
                ? getLibraryAgentHref(
                    graphID,
                    organizationId,
                    teamId,
                    executionID,
                    "runs",
                  )
                : undefined)
            }
          />
        );
      }
      const agent = output && asObject(output.agent);
      if (agent) return <AgentListCard agents={[agent]} />;
      const execution = output && asObject(output.execution);
      const items = execution && dictToOutputItems(execution.outputs);
      return items ? <OutputList items={items} /> : null;
    }
    case "view_agent_output": {
      const execution = output && asObject(output.execution);
      const items =
        (execution && dictToOutputItems(execution.outputs)) ??
        (output && asItems(output.outputs));
      return items ? <OutputList items={items} /> : null;
    }
    case "create_agent":
    case "customize_agent":
    case "edit_agent": {
      if (output && str(output, "suggested_goal")) {
        return <SuggestedGoalCard output={output} />;
      }
      const name = output && str(output, "agent_name", "name", "graph_name");
      if (!output || !name) return null;
      return str(output, "library_agent_link", "agent_page_link") ? (
        <AgentSavedCard output={output} />
      ) : (
        <AgentPreviewCard output={output} />
      );
    }
    case "run_sub_session":
    case "get_sub_session_result":
    case "delegate_to_expert":
    case "handoff_to_expert": {
      // A teammate's thread is their own workspace: delegated cards stay
      // minimal (who, status, elapsed, link) — no response preview, no live
      // step feed. Only the model's own run_sub_session shows its work here,
      // and it always will: `expert` is written solely by the backend's
      // apply_delegated_expert, which run_sub_session never calls (its subs
      // are same-scope by construction, so the identity is None anyway).
      const teammate =
        row.tool === "delegate_to_expert" || row.tool === "handoff_to_expert";
      const delegated = teammate || !!(output && asObject(output.expert));
      if (output && str(output, "status"))
        return (
          <SubSessionCard
            output={output}
            minimal={delegated}
            teammate={teammate}
          />
        );
      // A blocking delegate has no output while the teammate works — show
      // who's on it and what they were asked from the tool input instead.
      // Not for result polls: the delegation card above is already showing
      // this sub-session live, a second identical card would stack under it.
      return row.state === "running" &&
        row.tool !== "get_sub_session_result" ? (
        <SubSessionPendingCard input={row.input} minimal={delegated} />
      ) : null;
    }
    case "consult_teammate":
      return output ? <ConsultVerdictCard output={output} /> : null;
    case "find_agent":
    case "find_library_agent": {
      const agents = output && asItems(output.agents);
      return agents ? <AgentListCard agents={agents} /> : null;
    }
    case "find_block": {
      const blocks = output && asItems(output.blocks);
      return blocks ? <BlockListCard blocks={blocks} /> : null;
    }
    case "find_capability": {
      const items = output && asItems(output.capabilities);
      return items ? (
        <BlockListCard
          blocks={items.map((item) => capabilityAsBlockItem(item, tasksOn))}
        />
      ) : null;
    }
    case "run_block":
    case "continue_run_block":
    case "describe_capability":
    case "run_capability":
    case "resume_capability": {
      if (!output) return null;
      // Transcripts recorded while start_desktop was deferred (#14569 until
      // it went eager again) carry its result on a run_capability row: same
      // payload, same card.
      const desktop = desktopCard(output, readOnly);
      if (desktop) return desktop;
      const block = asObject(output.block);
      if (block) return <BlockListCard blocks={[block]} />;
      if (str(output, "block_name", "block_id"))
        return <BlockOutputCard output={output} />;
      if ("result" in output) return <KeyValueList value={output.result} />;
      return null;
    }
    case "connect_integration":
      return null;
    case "decompose_goal": {
      const steps = output && asItems(output.steps);
      return steps ? <PlanSteps steps={steps} /> : null;
    }
    case "validate_agent_graph":
      return output ? <ValidationCard output={output} /> : null;
    case "fix_agent_graph":
      return output ? <FixResultCard output={output} /> : null;
    // Interactive answering lives in the QuestionDock above the chat input;
    // the chain row keeps a read-only record of what was asked.
    case "ask_question": {
      const questions = extractClarifyingQuestions(row);
      return questions.length > 0 ? (
        <QuestionsCard
          questions={questions as unknown as Record<string, unknown>[]}
        />
      ) : null;
    }
    case "list_schedules": {
      const schedules = output && asItems(output.schedules);
      return schedules ? <ScheduleList schedules={schedules} /> : null;
    }
    case "schedule_followup":
      return output && str(output, "next_run_time") ? (
        <ScheduleCreatedCard
          title="Follow-up scheduled"
          nextRunTime={str(output, "next_run_time")}
          recurring={output.is_recurring === true}
        />
      ) : null;
    case "list_folders": {
      const folders = output && asItems(output.folders);
      return folders ? <FolderList folders={folders} /> : null;
    }
    case "create_folder":
    case "update_folder":
    case "move_folder": {
      const folder = output && asObject(output.folder);
      return folder ? <FolderList folders={[folder]} /> : null;
    }
    case "list_workspace_files": {
      const files = output && asItems(output.files);
      return files ? <FileList files={files} /> : null;
    }
    case "search_docs": {
      const results = output && asItems(output.results);
      return results ? <DocsList results={results} /> : null;
    }
    case "get_doc_page":
      return output && str(output, "title") ? (
        <DocsList results={[output]} />
      ) : null;
    case "setup_agent_webhook_trigger":
      return output &&
        (str(output, "webhook_url", "ingress_url") ||
          output.manual_setup_required === true) ? (
        <TriggerSetupCard output={output} />
      ) : null;
    case "search_feature_requests": {
      const results = output && asItems(output.results);
      return results ? <FeatureRequestList results={results} /> : null;
    }
    case "create_feature_request":
      return output
        ? (linkCard(output, input) ?? <KeyValueList value={output} />)
        : null;
    case "run_mcp_tool":
      return output && "result" in output ? (
        <KeyValueList value={output.result} />
      ) : null;
    case "read_skill":
      if (output && typeof output.version === "number") {
        return <SkillLoadedCard output={output} />;
      }
      return output ? <SkillCard output={output} /> : null;
    case "store_skill":
    case "delete_skill":
      return output ? <SkillCard output={output} /> : null;
    case "list_skills": {
      const names = output && chipStrings(output.skills, "name");
      return names ? <ChipList label="Skills" items={names} /> : null;
    }
    case "list_chat_platform_channels": {
      const names = output && chipStrings(output.channels, "name");
      return names ? (
        <ChipList label="Channels" items={names.map((name) => `#${name}`)} />
      ) : null;
    }
    case "web_search": {
      const items = output && asItems(output.results);
      const answer = output && str(output, "answer");
      if (items) return <SearchResults items={items} answer={answer} />;
      if (answer) return <KeyValueList value={answer} />;
      return null;
    }
    case "bash_exec":
      return <Terminal row={row} />;
    case "start_desktop":
      return output ? desktopCard(output, readOnly) : null;
    case "TodoWrite":
      return <TodoList row={row} />;
    case "read_workspace_file":
    case "write_workspace_file":
    case "delete_workspace_file":
    case "Read":
    case "Write":
      return <FileCard row={row} />;
  }
  return null;
}

interface Props {
  row: ChainRow;
  readOnly?: boolean;
}

export function ToolResult({ row, readOnly = false }: Props) {
  const output = asObject(row.output);
  const pendingQuestions = useContext(PendingQuestionsContext);

  // The latest unanswered clarifying questions are one card, so one form
  // hosts them: on the lifted copy of the first asking row, the one the chain
  // keeps mounted for its action card. Any other copy (a running row animating
  // out as its output lands, or a later ask_question in the same message)
  // keeps the read-only card from toolCard.
  if (row.lifted && pendingQuestions?.callIds[0] === row.key) {
    return (
      <QuestionsForm
        key={pendingQuestions.dockId}
        dockId={pendingQuestions.dockId}
        questions={pendingQuestions.questions}
      />
    );
  }

  if (!output && isDiffText(row.output)) {
    const input = asObject(row.input);
    return (
      <FileDiff
        file={
          input ? (str(input, "file_path", "path") ?? undefined) : undefined
        }
        diff={row.output}
      />
    );
  }

  if (row.held) {
    const approved = row.held.state === "approved";
    const ownCall = heldShowsOwnCall(row);
    const ran = row.output !== undefined && row.output !== "";
    return (
      <div className="flex flex-col gap-2">
        <HeldCallDetail held={row.held} showArgs={!ownCall} />
        {approved && (ran || ownCall) && (
          <ToolOutput row={row} readOnly={readOnly} />
        )}
      </div>
    );
  }

  return <ToolOutput row={row} readOnly={readOnly} />;
}

function ToolOutput({ row, readOnly }: Required<Props>) {
  const { tasksOn } = useContext(ChatCopyContext);
  const scope = useCopilotTenantScope();
  if (hasNoStepsBody(row, tasksOn)) return null;
  const helperRun =
    tasksOn && row.tool && SDK_HELPER_TOOLS.has(row.tool)
      ? subWorkKind(row.tool)
      : null;
  if (helperRun)
    return <KeyValueList value={subWorkBody(helperRun, row.output)} />;
  const output = asObject(row.output);
  const target = capabilityTargetRow(row);
  const card =
    toolCard(
      target,
      output,
      readOnly,
      tasksOn,
      scope.organizationId,
      scope.teamId,
    ) ??
    (target === row
      ? null
      : toolCard(
          row,
          output,
          readOnly,
          tasksOn,
          scope.organizationId,
          scope.teamId,
        ));
  if (card) return card;

  if (isBlankOutput(row.output)) return <KeyValueList value={NOTHING_FOUND} />;
  // An empty list can be the point of a change (the last grant revoked), so
  // what the tool said comes first.
  if (output && isEmptyResult(output))
    return <KeyValueList value={str(output, "message") ?? NOTHING_FOUND} />;
  if (!output) return <KeyValueList value={row.output} />;

  const data = stripBaseFields(output);

  const outputs = asItems(data.outputs) ?? dictToOutputItems(data.outputs);
  if (outputs) return <OutputList items={outputs} />;

  if (Object.keys(data).length === 0)
    return <KeyValueList value={str(output, "message") ?? ""} />;

  return (
    linkCard(data, asObject(target.input)) ??
    shapeCard(data) ?? <KeyValueList value={data} />
  );
}
