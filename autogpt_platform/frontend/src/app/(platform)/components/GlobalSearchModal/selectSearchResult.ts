import type { SearchResultItem } from "@/app/api/__generated__/models/searchResultItem";
import {
  getCopilotHref,
  getLibraryAgentHref,
} from "@/services/org-team/builder";
import { getWorkspaceDownloadHref } from "@/services/org-team/workspace";
import type { AppRouterInstance } from "next/dist/shared/lib/app-router-context.shared-runtime";

// Routes a selected global-search result to its destination. Chat sessions
// open on the copilot page via the ``sessionId`` query param so selection
// works from any page, not just copilot.
export function selectSearchResult(
  router: AppRouterInstance,
  item: SearchResultItem,
): void {
  switch (item.type) {
    case "chat_session":
      router.push(
        getCopilotHref(
          item.id,
          item.organization_id ?? null,
          item.team_id ?? null,
        ),
      );
      return;
    case "library_agent":
      router.push(
        getLibraryAgentHref(
          item.id,
          item.organization_id ?? null,
          item.team_id ?? null,
        ),
      );
      return;
    case "store_agent": {
      // Store-agent rows carry creator + slug in ``metadata`` so we can build
      // the marketplace URL without an extra fetch.
      const metadata = (item.metadata ?? {}) as {
        creator?: string;
        slug?: string;
      };
      if (metadata.creator && metadata.slug) {
        router.push(
          `/marketplace/agent/${encodeURIComponent(metadata.creator)}/${encodeURIComponent(metadata.slug)}`,
        );
      }
      return;
    }
    case "workspace_file":
      // No dedicated viewer route: the new tab opens the file's download
      // route, which serves it as a download, in the file's own workspace.
      window.open(
        getWorkspaceDownloadHref(
          item.id,
          item.organization_id ?? null,
          item.team_id ?? null,
        ),
        "_blank",
        "noopener,noreferrer",
      );
      return;
  }
}
