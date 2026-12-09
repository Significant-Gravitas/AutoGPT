import { expect, test } from "vitest";
import { reasonLine, toApprovalItem } from "../helpers";
import { heldReview } from "./fixtures";
import supervisorLines from "./supervisorLines.json";

// The backend words Home's rows and a channel's card (gate/supervisor_words.py)
// and writes these cases from its own test; the chat's card must agree.
test.each(supervisorLines)(
  "a supervisor reason reads as the backend words it: $line",
  ({ reason, doubt, line }) => {
    const item = toApprovalItem(
      heldReview({
        id: "r",
        tool: "bash_exec",
        reason,
        reasonKind: "supervisor",
        extra: { doubt },
      }),
    );

    expect(reasonLine(item)).toBe(line);
  },
);
