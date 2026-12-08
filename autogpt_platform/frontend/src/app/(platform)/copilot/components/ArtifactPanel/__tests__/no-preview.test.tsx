import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { toast } from "@/components/molecules/Toast/use-toast";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { useCopilotUIStore } from "../../../store";
import { fileItemToArtifactRef } from "../../ContextPanel/components/FilesTab/helpers";
import { ArtifactPanel } from "../ArtifactPanel";
import { downloadArtifact } from "../downloadArtifact";

vi.mock("../downloadArtifact", () => ({ downloadArtifact: vi.fn() }));
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn() }),
}));

const ZIP_BYTES = "PK\u0003\u0004[Content_Types].xml";
const NO_PREVIEW = "This file can't be previewed here.";

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

function fileItem(name: string, mime: string, size: number): WorkspaceFileItem {
  return {
    id: "22222222-0000-0000-0000-000000000000",
    name,
    path: `/${name}`,
    mime_type: mime,
    size_bytes: size,
    origin: "generated",
    created_at: "2026-12-08T04:00:00Z",
  };
}

const WORD_FILE = fileItem(
  "Besluit.docx",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  20_000,
);

let fetched: string[];

beforeEach(() => {
  fetched = [];
  vi.mocked(downloadArtifact).mockReset();
  vi.mocked(toast).mockReset();
  vi.stubGlobal("ResizeObserver", ResizeObserverStub);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      fetched.push(String(input));
      return new Response(ZIP_BYTES, { status: 200 });
    }),
  );
  useCopilotUIStore.setState((s) => ({
    artifactPanel: {
      ...s.artifactPanel,
      isOpen: true,
      activeArtifact: null,
      history: [],
      activeTab: "files",
    },
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test.each([
  ["a Word file", WORD_FILE],
  [
    "a text file over the preview size",
    fileItem("run.log", "text/plain", 11 * 1024 * 1024),
  ],
])(
  "%s opened from the chat's file list offers a download, never its bytes",
  async (_, item) => {
    useCopilotUIStore.getState().openArtifact(fileItemToArtifactRef(item));
    render(<ArtifactPanel />);

    expect(await screen.findByText(NO_PREVIEW)).toBeDefined();
    expect(screen.queryByText(/Content_Types/)).toBeNull();
    expect(fetched).toEqual([]);
  },
);

test("its Download downloads the file, and says so when that fails", async () => {
  vi.mocked(downloadArtifact).mockRejectedValueOnce(new Error("offline"));
  const ref = fileItemToArtifactRef(WORD_FILE);
  useCopilotUIStore.getState().openArtifact(ref);
  render(<ArtifactPanel />);

  const message = await screen.findByText(NO_PREVIEW);
  const state = message.parentElement;
  if (!state) throw new Error("no-preview state not rendered");
  fireEvent.click(within(state).getByRole("button", { name: "Download" }));

  expect(downloadArtifact).toHaveBeenCalledWith(ref);
  await waitFor(() =>
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Download failed" }),
    ),
  );
});
