import { getBlockDisplayName } from "../../helpers/toolDisplay";
import { plainTitle } from "../../tools/GenericTool/subWorkWords";
import {
  quoted,
  quotedName,
  type ToolDisplayContext,
  type ToolInput,
  type ToolMeta,
} from "./toolCatalog.shared";

/** A step's name, never its id. Block names stay as they are. */
function stepName(_input: ToolInput, context: ToolDisplayContext) {
  return quotedName(getBlockDisplayName(context.displayName, context.output));
}

const RUN_A_STEP = { running: "Running a step", done: "Ran a step" };
const CONTINUE_A_STEP = {
  running: "Continuing a step",
  done: "Continued a step",
};

/** With tasks on, these rows name the outcome: never subtask, sub-session or
 *  block, never a prompt and never an id. A part of the task is named by its
 *  title. With tasks off the chain reads the catalog as it always has. */
export const TASKS_ON_CATALOG: Record<string, ToolMeta> = {
  find_block: {
    category: "block",
    running: "Looking for what can help with",
    done: "Looked for what can help with",
    subject: (input) => quoted(input, "query"),
    alone: {
      running: "Looking for what can help",
      done: "Found what can help",
    },
  },
  run_sub_session: {
    category: "agent",
    running: "Starting a part of the task:",
    done: "Finished a part of the task:",
    subject: (input) => quotedName(plainTitle(input.title)),
    alone: {
      running: "Starting a part of the task",
      done: "Finished a part of the task",
    },
  },
  get_sub_session_result: {
    category: "agent",
    running: "Checking on a part of the task",
    done: "Caught up on a part of the task",
  },
  run_block: {
    category: "block",
    running: "Running",
    done: "Ran",
    subject: stepName,
    alone: RUN_A_STEP,
  },
  run_capability: {
    category: "block",
    running: "Running",
    done: "Ran",
    subject: stepName,
    alone: RUN_A_STEP,
  },
  continue_run_block: {
    category: "block",
    running: "Continuing",
    done: "Continued",
    subject: stepName,
    alone: CONTINUE_A_STEP,
  },
  resume_capability: {
    category: "block",
    running: "Continuing",
    done: "Continued",
    subject: stepName,
    alone: CONTINUE_A_STEP,
  },
  describe_capability: {
    category: "block",
    running: "Reading how a step works",
    done: "Read how a step works",
  },
};
