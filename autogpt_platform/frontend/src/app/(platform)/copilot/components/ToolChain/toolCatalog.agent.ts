import { quoted, quotedName, type ToolMeta } from "./toolCatalog.shared";
import { getAgentDisplayName } from "../../helpers/toolDisplay";
import { getExpertWords } from "@/services/experts/experts-label";

export const AGENT_TOOL_CATALOG: Record<string, ToolMeta> = {
  add_understanding: {
    category: "memory",
    running: "Noting context",
    done: "Noted context",
  },
  create_agent: {
    category: "agent-build",
    running: "Creating workflow",
    done: "Created workflow",
  },
  customize_agent: {
    category: "agent-build",
    running: "Customizing workflow",
    done: "Customized workflow",
  },
  edit_agent: {
    category: "agent-build",
    running: "Editing workflow",
    done: "Edited workflow",
  },
  validate_agent_graph: {
    category: "agent-build",
    running: "Validating workflow",
    done: "Validated workflow",
  },
  fix_agent_graph: {
    category: "agent-build",
    running: "Fixing workflow",
    done: "Fixed workflow",
  },
  enter_agent_building_mode: {
    category: "agent-build",
    running: "Entering building mode",
    done: "Entered building mode",
  },
  get_agent_building_guide: {
    category: "docs",
    running: "Reading the workflow building guide",
    done: "Read the workflow building guide",
  },
  decompose_goal: {
    category: "plan",
    running: "Breaking down the goal",
    done: "Broke down the goal",
    subject: (input, context) => quoted(input, "goal", 50, context),
  },
  find_block: {
    category: "block",
    running: "Finding blocks for",
    done: "Found blocks for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  find_agent: {
    category: "agent",
    running: "Finding workflows for",
    done: "Found workflows for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  find_library_agent: {
    category: "agent",
    running: "Searching your library for",
    done: "Searched your library for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  memory_search: {
    category: "memory",
    running: "Searching memory for",
    done: "Searched memory for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  memory_store: {
    category: "memory",
    running: "Storing memory",
    done: "Stored memory",
    subject: (input, context) => quoted(input, "name", 50, context),
  },
  memory_forget_search: {
    category: "memory",
    running: "Finding memories to forget",
    done: "Found memories to forget",
  },
  memory_forget_confirm: {
    category: "memory",
    running: "Forgetting memories",
    done: "Forgot memories",
  },
  create_folder: {
    category: "folder",
    running: "Creating folder",
    done: "Created folder",
    subject: (input, context) => quoted(input, "name", 50, context),
  },
  list_folders: {
    category: "folder",
    running: "Listing folders",
    done: "Listed folders",
    empty: "none yet",
  },
  update_folder: {
    category: "folder",
    running: "Updating folder",
    done: "Updated folder",
    subject: (input, context) => quoted(input, "name", 50, context),
  },
  move_folder: {
    category: "folder",
    running: "Moving folder",
    done: "Moved folder",
  },
  delete_folder: {
    category: "folder",
    running: "Deleting folder",
    done: "Deleted folder",
  },
  move_agents_to_folder: {
    category: "folder",
    running: "Moving workflows to folder",
    done: "Moved workflows to folder",
  },
  run_agent: {
    category: "agent",
    running: "Running workflow",
    done: "Ran workflow",
    subject: (_input, context) =>
      quotedName(
        getAgentDisplayName(context.displayName, context.output),
        50,
        context,
      ),
  },
  view_agent_output: {
    category: "agent",
    running: "Viewing workflow output",
    done: "Viewed workflow output",
  },
  share_run: {
    category: "agent",
    running: "Sharing workflow run",
    done: "Shared workflow run",
  },
  unshare_run: {
    category: "agent",
    running: "Stopping sharing workflow run",
    done: "Stopped sharing workflow run",
  },
  run_sub_session: {
    category: "agent",
    running: "Delegating subtask:",
    done: "Subtask completed:",
    subject: (input, context) => quoted(input, "prompt", 45, context),
  },
  get_sub_session_result: {
    category: "agent",
    running: "Checking the sub-session's progress",
    done: "Caught up with the sub-session",
  },
  delegate_to_expert: {
    category: "agent",
    running: "Handing off to a teammate:",
    done: "Teammate handled:",
    subject: (input, context) => quoted(input, "prompt", 45, context),
  },
  consult_teammate: {
    category: "team",
    running: "Asking a teammate to check:",
    done: "Teammate checked:",
    subject: (input, context) => quoted(input, "question", 45, context),
  },
  find_session: {
    category: "team",
    running: "Looking for a session",
    done: "Found sessions",
  },
  message_session: {
    category: "team",
    running: "Messaging a session:",
    done: "Messaged a session:",
    subject: (input, context) => quoted(input, "message", 45, context),
  },
  handoff_to_expert: {
    category: "agent",
    running: "Handing over:",
    done: "Handed over:",
    subject: (input, context) => quoted(input, "prompt", 45, context),
  },
  hire_expert: {
    category: "team",
    running: "Drafting a hire",
    done: "Ready to hire",
  },
  raise_expert: {
    category: "team",
    running: "Writing a charter for",
    done: "Ready to create",
    subject: (input, context) => quoted(input, "name", 30, context),
  },
  update_expert: {
    category: "team",
    running: "Updating",
    done: "Updated",
    subject: (input, context) => quoted(input, "name", 30, context),
  },
  confirm_expert_change: {
    category: "team",
    running: "Adding to the team",
    done: "Added to the team",
  },
  update_expert_soul: {
    category: "team",
    running: "Drafting a Soul update",
    done: "Soul update ready",
  },
  confirm_expert_soul_update: {
    category: "team",
    running: "Updating the Soul",
    done: "Updated the Soul",
  },
  expert_onboarding: {
    category: "question",
    running: "Preparing a few questions",
    done: "Asked a few questions",
  },
  list_team: {
    category: "team",
    get running() {
      return getExpertWords().checking;
    },
    get done() {
      return getExpertWords().checked;
    },
    empty: "no one yet",
  },
  list_team_tasks: {
    category: "team",
    running: "Checking the team's tasks",
    done: "Checked the team's tasks",
    empty: "none yet",
  },
  offer_next_step: {
    category: "team",
    running: "Offering a next step",
    done: "Offered a next step",
  },
  list_expert_chats: {
    category: "team",
    running: "Looking through expert chats",
    done: "Looked through expert chats",
    empty: "none yet",
  },
  read_expert_chat: {
    category: "team",
    running: "Reading an expert chat",
    done: "Read an expert chat",
  },
  list_expert_workflows: {
    category: "team",
    running: "Checking an expert's workflows",
    done: "Checked an expert's workflows",
    empty: "none yet",
  },
  install_expert_workflow: {
    category: "team",
    running: "Adding a workflow to an expert",
    done: "Added a workflow to an expert",
  },
  remove_expert_workflow: {
    category: "team",
    running: "Removing a workflow from an expert",
    done: "Removed a workflow from an expert",
  },
  list_expert_credentials: {
    category: "team",
    running: "Checking an expert's credentials",
    done: "Checked an expert's credentials",
    empty: "none yet",
  },
  grant_expert_credential: {
    category: "team",
    running: "Granting an expert access",
    done: "Granted an expert access",
  },
  revoke_expert_credential: {
    category: "team",
    running: "Revoking an expert's access",
    done: "Revoked an expert's access",
  },
  request_credential_grant: {
    category: "team",
    running: "Asking you for access",
    done: "Asked you for access",
  },
};
