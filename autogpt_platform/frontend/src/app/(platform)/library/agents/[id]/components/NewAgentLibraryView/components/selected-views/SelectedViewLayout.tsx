import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Breadcrumbs } from "@/components/molecules/Breadcrumbs/Breadcrumbs";
import { AGENT_LIBRARY_SECTION_PADDING_X } from "../../helpers";
import { AgentSettingsModal } from "../modals/AgentSettingsModal/AgentSettingsModal";
import { SectionWrap } from "../other/SectionWrap";
import { getLibraryAgentHref } from "@/services/org-team/builder";

interface Props {
  agent: LibraryAgent;
  children: React.ReactNode;
  banner?: React.ReactNode;
  additionalBreadcrumb?: { name: string; link?: string };
}

export function SelectedViewLayout(props: Props) {
  return (
    <SectionWrap className="relative mb-3 flex min-h-0 flex-1 flex-col">
      <div
        className={`${AGENT_LIBRARY_SECTION_PADDING_X} flex-shrink-0 border-b border-separator pb-0 lg:pb-4`}
      >
        {props.banner}
        <div className="flex w-full items-start justify-between gap-2 md:items-center">
          <div className="min-w-0 [overflow-wrap:anywhere]">
            <Breadcrumbs
              items={[
                { name: "My Library", link: "/library" },
                {
                  name: props.agent.name,
                  link: getLibraryAgentHref(
                    props.agent.id,
                    props.agent.organization_id ?? null,
                    props.agent.team_id ?? null,
                  ),
                },
                ...(props.additionalBreadcrumb
                  ? [props.additionalBreadcrumb]
                  : []),
              ]}
            />
          </div>
          {/* Taller than the line it stands beside, which keeps its height. */}
          <div className="-my-2 shrink-0 max-md:-mr-2">
            <AgentSettingsModal agent={props.agent} />
          </div>
        </div>
      </div>
      <div className="flex min-h-0 flex-1 flex-col overflow-x-visible overflow-y-auto">
        {props.children}
      </div>
    </SectionWrap>
  );
}
