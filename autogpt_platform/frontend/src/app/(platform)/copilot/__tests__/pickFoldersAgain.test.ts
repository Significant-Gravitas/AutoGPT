import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
import { describe, expect, test } from "vitest";
import { pickFoldersAgain } from "../pickFoldersAgain";

const LIST =
  "http://localhost:3000/api/proxy/api/copilot/executors/m/directories";

// Folders by path, two to a page, as the computer lists them: its top folders
// first, and then what is inside the one asked for.
function onTheComputer(tops: string[], paths: string[]) {
  let browses = 0;
  server.use(
    http.post(LIST, async ({ request }) => {
      const body = (await request.json()) as {
        browse_id: string | null;
        directory_ref: string | null;
        cursor?: string;
      };
      const parent = body.directory_ref;
      const inside = parent
        ? paths.filter((path) => {
            const rest = path.startsWith(parent) && path.slice(parent.length);
            return rest && /^[\\/]?[^\\/]+$/.test(rest);
          })
        : tops;
      const start = Number(body.cursor ?? 0);
      const entry = (path: string) => ({
        directory_ref: path,
        name: path,
        path,
      });
      return HttpResponse.json({
        connection_id: "c",
        browse_id: body.browse_id ?? `browse-${(browses += 1)}`,
        current: parent ? entry(parent) : null,
        entries: inside.slice(start, start + 2).map(entry),
        next_cursor: inside.length > start + 2 ? String(start + 2) : null,
        expires_at: 0,
      });
    }),
  );
}

function picked(displayPath: string, ...extras: string[]) {
  const used = { browseID: "used", directoryRef: "used" };
  return {
    kind: "local" as const,
    machineID: "m",
    machineLabel: "Workstation",
    connectionID: "c",
    ...used,
    displayPath,
    extraFolders: extras.map((path) => ({ ...used, displayPath: path })),
  };
}

describe("pickFoldersAgain", () => {
  test("finds each folder again, past the first page and below the top", async () => {
    onTheComputer(
      ["/home/ada", "/"],
      ["/home/ada/a", "/home/ada/b", "/home/ada/work", "/home/ada/work/app"],
    );

    const again = await pickFoldersAgain(picked("/home/ada/work/app", "/"));

    expect(again).toMatchObject({
      machineID: "m",
      directoryRef: "/home/ada/work/app",
      displayPath: "/home/ada/work/app",
      extraFolders: [{ directoryRef: "/", displayPath: "/" }],
    });
    const browses = [again!.browseID, again!.extraFolders![0].browseID];
    expect(new Set([...browses, "used"]).size).toBe(3);
  });

  test("goes down a Windows drive", async () => {
    onTheComputer(["C:\\"], ["C:\\Work", "C:\\Work\\app", "C:\\Workshop"]);

    const again = await pickFoldersAgain(picked("C:\\Work\\app"));

    expect(again).toMatchObject({ directoryRef: "C:\\Work\\app" });
  });

  test("an added folder that is gone keeps its old pick", async () => {
    onTheComputer(["/home/ada"], ["/home/ada/app"]);

    const again = await pickFoldersAgain(
      picked("/home/ada/app", "/home/ada/gone"),
    );

    expect(again?.directoryRef).toBe("/home/ada/app");
    expect(again?.extraFolders).toEqual([
      { browseID: "used", directoryRef: "used", displayPath: "/home/ada/gone" },
    ]);
  });

  test("is null when the first folder can't be found, or the computer can't be asked", async () => {
    onTheComputer(["/home/ada"], ["/home/ada/docs"]);
    expect(
      await pickFoldersAgain(picked("/home/ada/app", "/home/ada/docs")),
    ).toBeNull();

    server.use(http.post(LIST, () => HttpResponse.json({}, { status: 409 })));
    expect(await pickFoldersAgain(picked("/home/ada/docs"))).toBeNull();
  });
});
