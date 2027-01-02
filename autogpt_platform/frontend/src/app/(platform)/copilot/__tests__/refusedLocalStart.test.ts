import { ApiError } from "@/lib/api-error";
import { describe, expect, it } from "vitest";
import { refusedLocalStart } from "../refusedLocalStart";

const PROJECT_TARGET = {
  kind: "local" as const,
  machineID: "machine-1",
  machineLabel: "Workstation",
  connectionID: "connection-1",
  browseID: null,
  directoryRef: null,
  displayPath: null,
  projectID: "p1",
  projectName: "Storefront",
};

describe("refusedLocalStart with a saved project", () => {
  it("drops a project that can't be used and keeps the computer", async () => {
    const error = new ApiError("That project no longer exists.", 409, {
      detail: {
        code: "PROJECT_UNAVAILABLE",
        message: "That project no longer exists.",
      },
    });

    const refused = await refusedLocalStart(error, PROJECT_TARGET);

    expect(refused.message).toBe("That project no longer exists.");
    expect(refused.target).toEqual({
      ...PROJECT_TARGET,
      projectID: null,
      projectName: null,
    });
  });

  it("keeps the project chosen and names the folders that are gone", async () => {
    const error = new ApiError("Conflict", 409, {
      detail: {
        code: "PROJECT_FOLDERS_MISSING",
        missing_folders: ["/work/app", "/work/docs"],
      },
    });

    const refused = await refusedLocalStart(error, PROJECT_TARGET);

    expect(refused.title).toBe("Project folders not found");
    expect(refused.message).toContain("/work/app");
    expect(refused.message).toContain("/work/docs");
    expect(refused.target).toEqual(PROJECT_TARGET);
  });

  it("drops the project when the connection changed", async () => {
    const error = new ApiError("Conflict", 409, { detail: "stale" });

    const refused = await refusedLocalStart(error, PROJECT_TARGET);

    expect(refused.title).toBe("Local PC connection changed");
    expect(refused.target).toMatchObject({
      connectionID: null,
      projectID: null,
      projectName: null,
    });
  });
});
