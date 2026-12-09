import type { ToolUIPart } from "ai";
import type { ReactNode } from "react";
import {
  ContentCodeBlock,
  ContentMessage,
} from "../../components/ToolAccordion/AccordionContent";
import { extractToolName, subWorkKind } from "./helpers";
import {
  SUB_WORK_WAITING,
  subWorkHeading,
  subWorkPhase,
  subWorkTitle,
} from "./subWorkWords";

interface SubWorkAccordion {
  title: string;
  description?: string;
  content: ReactNode;
}

/** With tasks on, a part of the task's accordion says what happened to it
 *  and names it by its title, never by an id. Its content is the raw
 *  result, as every tool's is. */
export function getSubWorkAccordionData(
  part: ToolUIPart,
  output: Record<string, unknown>,
): SubWorkAccordion | null {
  const kind = subWorkKind(extractToolName(part));
  if (!kind) return null;
  const phase = subWorkPhase(kind, part.state, output);
  const title = kind === "start" ? subWorkTitle(part.input) : null;
  return {
    title: subWorkHeading(kind, phase),
    description: title ?? undefined,
    content:
      phase === "still-running" ? (
        <ContentMessage>{SUB_WORK_WAITING}</ContentMessage>
      ) : phase === "background" ? (
        <ContentMessage>
          Running in the background. Results will appear here when ready.
        </ContentMessage>
      ) : (
        <ContentCodeBlock>{JSON.stringify(output, null, 2)}</ContentCodeBlock>
      ),
  };
}
