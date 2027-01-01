import { Toaster } from "@/components/molecules/Toast/toaster";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { toast } from "sonner";
import { afterEach, beforeEach, expect, it } from "vitest";

import { sayInstalled } from "../sayInstalled";

const MARIA = { id: "maria", name: "Maria", organization_id: "org-acme" };
const REMY = { ...MARIA, id: "remy", name: "Remy" };
const FINDER = { name: "Keyword finder", library_agent_id: "library-finder" };
const OLDER = "Maria already has an older version of Keyword finder";

beforeEach(() => void render(<Toaster />));
afterEach(() => void toast.dismiss());

it("says it once for an expert, however often it is asked", async () => {
  for (const expert of [MARIA, MARIA, REMY]) {
    sayInstalled({ expert, workflow: FINDER, alreadyThere: "older_version" });
  }
  await screen.findByText(
    "Remy already has an older version of Keyword finder",
  );
  expect(screen.getAllByText(OLDER)).toHaveLength(1);
});

it("is gone once the workflow is opened from it", async () => {
  sayInstalled({
    expert: MARIA,
    workflow: FINDER,
    alreadyThere: "older_version",
  });
  await userEvent.click(
    await screen.findByRole("link", { name: "Open workflow" }),
  );
  await waitFor(() => expect(screen.queryByText(OLDER)).toBeNull());
});

it("promises no update where there is nothing to open", async () => {
  sayInstalled({
    expert: MARIA,
    workflow: { ...FINDER, library_agent_id: null },
    alreadyThere: "older_version",
  });
  expect(await screen.findByText(OLDER)).toBeDefined();
  expect(screen.getByText("Nothing was changed.")).toBeDefined();
  expect(screen.queryByRole("link", { name: "Open workflow" })).toBeNull();
});

it("says that it is installed for an answer it doesn't know yet", async () => {
  sayInstalled({
    expert: MARIA,
    workflow: FINDER,
    alreadyThere: "something_new" as never,
  });
  expect(await screen.findByText("Installed on Maria")).toBeDefined();
});
