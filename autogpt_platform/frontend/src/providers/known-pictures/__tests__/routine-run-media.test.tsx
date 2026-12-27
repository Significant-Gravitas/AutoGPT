import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { MessageResponse } from "@/components/organisms/Message/Message";
import { cleanup, render, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { RoutineRunMedia } from "../known-pictures";

const PICTURE = "https://pictures.example/a.png?x=1";
const RESULT = `Two new ones. ![chart](${PICTURE})`;

afterEach(cleanup);

async function drawn(isRun?: boolean) {
  const { container } = render(
    <RoutineRunMedia isRun={isRun}>
      <MessageResponse>{RESULT}</MessageResponse>
    </RoutineRunMedia>,
  );
  await waitFor(() => expect(container.textContent).toContain("Two new ones"));
  return container.querySelector("img")?.getAttribute("src") ?? null;
}

describe("a routine's run", () => {
  it("asks no other site for a picture, unless told it isn't one", async () => {
    expect(await drawn()).toBeNull();
    expect(await drawn(true)).toBeNull();
    expect(await drawn(false)).toBe(PICTURE);
  });

  // What reads a run from the API, and the file that puts the guard around it.
  const GUARDED_BY: Record<string, string> = {
    "app/(platform)/copilot/useChatSession.ts":
      "app/(platform)/copilot/CopilotChatHost.tsx",
  };

  it("is drawn inside RoutineRunMedia wherever it is read", () => {
    const root = path.resolve(__dirname, "../../..");
    const readsRuns =
      /\b(?:\w*(?:List|list)TeamExpertRuns\w*|\w*(?:Read|read)TeamExpertRun\w*|TeamExpertRun\w*|team_routine_run)\b/;
    const sources = readdirSync(root, { recursive: true, encoding: "utf8" })
      .map((file) => file.replaceAll("\\", "/"))
      .filter(
        (file) =>
          /\.tsx?$/.test(file) &&
          !/__generated__|__tests__|\.test\./.test(file),
      )
      .map((file) => ({
        file,
        source: readFileSync(path.join(root, file), "utf8"),
      }));
    const readers = sources
      .filter(({ source }) => readsRuns.test(source))
      .map(({ file }) => file);
    const guards = sources
      .filter(({ source }) => source.includes("<RoutineRunMedia"))
      .map(({ file }) => file);
    // A new one belongs in the list, with the guard around what it draws.
    expect(readers).toEqual(Object.keys(GUARDED_BY));
    expect(guards).toEqual(expect.arrayContaining(Object.values(GUARDED_BY)));
  });
});
