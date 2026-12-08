import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { cleanup, render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { useCopilotUIStore } from "../../../store";
import { fileItemToArtifactRef } from "../../ContextPanel/components/FilesTab/helpers";
import { ArtifactPanel } from "../ArtifactPanel";

const ZIP_BYTES = "PK\u0003\u0004[Content_Types].xml";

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

let fetched: string[];

beforeEach(() => {
  fetched = [];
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
  [
    "a Word file",
    fileItem(
      "Besluit.docx",
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
      20_000,
    ),
  ],
  [
    "a text file over the preview size",
    fileItem("run.log", "text/plain", 11 * 1024 * 1024),
  ],
])(
  "%s opened from the chat's file list offers a download, never its bytes",
  async (_, item) => {
    useCopilotUIStore.getState().openArtifact(fileItemToArtifactRef(item));
    render(<ArtifactPanel />);

    expect(
      await screen.findByText("This file can't be previewed here."),
    ).toBeDefined();
    expect(screen.queryByText(/Content_Types/)).toBeNull();
    expect(fetched).toEqual([]);
  },
);
