import { expect, test, vi } from "vitest";

import { getGetV1GetSharedExecutionMockHandler200 } from "@/app/api/__generated__/endpoints/default/default.msw";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import SharePage from "../page";

const TOKEN = "550e8400-e29b-41d4-a716-446655440000";

vi.mock("next/navigation", () => ({
  useParams: () => ({ token: TOKEN }),
  usePathname: () => `/share/${TOKEN}`,
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}));

test.each(["audio/x-wav", "audio/wav", "audio/mpeg"])(
  "plays a track saved in the workspace as %s",
  async (mimeType) => {
    server.use(
      getGetV1GetSharedExecutionMockHandler200({
        id: "exec-1",
        graph_name: "Jingle maker",
        graph_description: "",
        status: "COMPLETED",
        created_at: new Date("2026-05-12T00:00:00Z"),
        outputs: { track: [`workspace://file-1#${mimeType}`] },
      }),
    );

    render(<SharePage />);

    expect(await screen.findByText("track")).toBeDefined();
    await waitFor(() =>
      expect(document.querySelector("audio source")?.getAttribute("src")).toBe(
        `/api/proxy/api/internal/public/shared/${TOKEN}/files/file-1/download`,
      ),
    );
  },
);
