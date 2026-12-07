import { formatWhen } from "../../../ToolChain/resultHelpers";

/** What opening a run needs: its execution and either id of its workflow. */
export interface RunRef {
  executionId: string;
  graphId: string | null;
  libraryAgentId: string | null;
  name: string;
}

/** Generated models type timestamps as Date; the JSON holds strings. */
export function formatRunTime(value: Date | string | null | undefined) {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return null;
  return formatWhen(date.toISOString());
}

export function getLibraryRunHref(libraryAgentId: string, executionId: string) {
  return `/library/agents/${libraryAgentId}?activeTab=runs&activeItem=${executionId}`;
}
