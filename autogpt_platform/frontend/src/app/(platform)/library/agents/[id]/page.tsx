import type { Metadata } from "next";
import { AgentTabTitle } from "./components/AgentTabTitle/AgentTabTitle";
import { NewAgentLibraryView } from "./components/NewAgentLibraryView/NewAgentLibraryView";

// The tab is named after the workflow, which only the browser loads, so
// AgentTabTitle renders the title. A title from Next as well would race it,
// and Next's, streamed in after the page, would win.
export const metadata: Metadata = { title: null };

export default function AgentLibraryPage() {
  return (
    <>
      <AgentTabTitle isAnnounced />
      <NewAgentLibraryView />
    </>
  );
}
