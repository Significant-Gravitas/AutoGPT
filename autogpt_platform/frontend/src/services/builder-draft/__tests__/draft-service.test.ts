import type { BuilderDraft } from "@/lib/dexie/db";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import { environment } from "@/services/environment";
import {
  clearTempFlowId,
  draftService,
  getOrCreateTempFlowId,
  getTempFlowId,
  type DraftData,
} from "../draft-service";

// IndexedDB does not exist in happy-dom; drafts live in memory instead.
const drafts = vi.hoisted(() => new Map<string, unknown>());
const broken = vi.hoisted(() => ({ value: false }));
vi.mock("@/lib/dexie/db", () => ({
  DRAFT_EXPIRY_MS: 24 * 60 * 60 * 1000,
  db: {
    drafts: {
      put: async (draft: { id: string }) => {
        drafts.set(draft.id, draft);
      },
      get: async (id: string) => drafts.get(id),
      delete: async (id: string) => {
        drafts.delete(id);
      },
    },
  },
  cleanupExpiredDrafts: async () => 0,
  deleteDraftIf: async (id: string, condition: (draft: unknown) => boolean) => {
    if (broken.value) throw new Error("storage is unavailable");
    const draft = drafts.get(id);
    return draft && condition(draft) && drafts.delete(id) ? 1 : 0;
  },
}));

const TEMP_ID = /^temp_[0-9a-f-]{36}$/;

// Chrome before 92 and plain-HTTP origins have no crypto.randomUUID.
describe("getOrCreateTempFlowId where crypto.randomUUID is missing", () => {
  beforeEach(() => {
    const originalCrypto = globalThis.crypto;
    vi.stubGlobal("crypto", {
      getRandomValues: originalCrypto.getRandomValues.bind(originalCrypto),
    });
  });

  afterEach(() => {
    clearTempFlowId();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("makes one temp id and keeps it for the session", () => {
    const first = getOrCreateTempFlowId();

    expect(first).toMatch(TEMP_ID);
    expect(getOrCreateTempFlowId()).toBe(first);
  });

  it("makes a temp id on the server", () => {
    vi.spyOn(environment, "isServerSide").mockReturnValue(true);

    expect(getOrCreateTempFlowId()).toMatch(TEMP_ID);
  });
});

describe("the unsaved workflow of each organization", () => {
  afterEach(() => window.sessionStorage.clear());

  it("is its own", () => {
    const first = getOrCreateTempFlowId("org-1");

    expect(getTempFlowId("org-2")).toBeNull();
    expect(getOrCreateTempFlowId("org-2")).not.toBe(first);
    expect(getTempFlowId("org-1")).toBe(first);
  });

  it("takes over the one from before organizations had their own, once", () => {
    const shared = getOrCreateTempFlowId();

    expect(getTempFlowId("org-1")).toBe(shared);
    expect(getTempFlowId("org-2")).toBeNull();
    expect(getTempFlowId()).toBeNull();
  });
});

describe("a draft once a save is confirmed", () => {
  function canvas(input: string) {
    return {
      nodes: [{ id: "1", data: { hardcodedValues: { input } } }],
      edges: [],
    } as unknown as Pick<DraftData, "nodes" | "edges">;
  }

  beforeEach(async () => {
    drafts.clear();
    await draftService.saveDraft(
      "flow",
      {
        ...canvas("stored"),
        graphSchemas: { input: null, credentials: null, output: null },
        nodeCounter: 1,
      },
      "user-1",
    );
  });

  it("goes if it is what was saved", async () => {
    expect(await draftService.deleteSavedDraft("flow", canvas("stored"))).toBe(
      true,
    );
    expect(drafts.has("flow")).toBe(false);
  });

  it("doesn't fail the save if it can't be deleted", async () => {
    broken.value = true;
    vi.spyOn(console, "error").mockImplementation(() => {});
    onTestFinished(() => {
      broken.value = false;
      vi.restoreAllMocks();
    });

    expect(await draftService.deleteSavedDraft("flow", canvas("stored"))).toBe(
      false,
    );
  });

  it("stays if it is anything else", async () => {
    expect(await draftService.deleteSavedDraft("flow", canvas("saved"))).toBe(
      false,
    );
    expect(drafts.has("flow")).toBe(true);
  });
});

describe("draftService and the account that saved a draft", () => {
  const FLOW_ID = "temp_flow";
  const DATA: DraftData = {
    nodes: [],
    edges: [],
    graphSchemas: { input: null, credentials: null, output: null },
    nodeCounter: 3,
  };

  beforeEach(() => {
    drafts.clear();
  });

  it("gives a draft back to the account that saved it", async () => {
    await draftService.saveDraft(FLOW_ID, DATA, "user-1");

    expect(await draftService.loadDraft(FLOW_ID, "user-1")).toMatchObject({
      id: FLOW_ID,
      ownerId: "user-1",
      nodeCounter: 3,
    });
  });

  it("discards a draft another account saved instead of giving it back", async () => {
    await draftService.saveDraft(FLOW_ID, DATA, "user-1");

    expect(await draftService.loadDraft(FLOW_ID, "user-2")).toBeNull();
    expect(drafts.has(FLOW_ID)).toBe(false);
  });

  it("discards a draft saved before drafts recorded their owner", async () => {
    const legacy: BuilderDraft = {
      id: FLOW_ID,
      ...DATA,
      savedAt: Date.now(),
    };
    drafts.set(FLOW_ID, legacy);

    expect(await draftService.loadDraft(FLOW_ID, "user-1")).toBeNull();
    expect(drafts.has(FLOW_ID)).toBe(false);
  });
});
