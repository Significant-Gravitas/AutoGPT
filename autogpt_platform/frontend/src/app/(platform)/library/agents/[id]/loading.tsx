import { AgentTabTitle } from "./components/AgentTabTitle/AgentTabTitle";
import { AgentRunsLoading } from "./components/NewAgentLibraryView/components/other/AgentRunsLoading";

// The route gives Next no title (page.tsx), so while it loads the tab's
// title comes from here, or it would have none.
export default function AgentLibraryLoading() {
  return (
    <>
      <AgentTabTitle />
      <AgentRunsLoading />
    </>
  );
}
