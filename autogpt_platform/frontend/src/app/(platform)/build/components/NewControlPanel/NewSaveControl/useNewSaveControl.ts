import { useCallback, useEffect } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import * as z from "zod";
import { parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import {
  getGetV1GetSpecificGraphQueryKey,
  useGetV1GetSpecificGraph,
} from "@/app/api/__generated__/endpoints/graphs/graphs";
import { GraphModel } from "@/app/api/__generated__/models/graphModel";
import { useControlPanelStore } from "../../../stores/controlPanelStore";
import { useSaveGraph } from "../../../hooks/useSaveGraph";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { getSavedLine } from "@/components/contextual/TeamPicker/teamActions";
import { useWorkPlace } from "@/components/contextual/TeamPicker/useWorkPlace";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useBuilderTenantScope } from "../../../hooks/useBuilderTenantScope";
import { retryUnlessClientError } from "../../../helpers/graphLoadError";

const formSchema = z.object({
  name: z.string().min(1, "Name is required").max(100),
  description: z.string().max(500),
});

type SaveableGraphFormValues = z.infer<typeof formSchema>;

export const useNewSaveControl = () => {
  const tenantScope = useBuilderTenantScope();
  const { saveControlOpen, forceOpenSave, setSaveControlOpen } =
    useControlPanelStore();

  const onSuccess = (graph: GraphModel) => {
    setSaveControlOpen(false);
    teamSelection.forgetCompanyWide();
    form.reset({
      name: graph.name,
      description: graph.description,
    });
  };

  // Where a first save puts a new workflow. A later one leaves the workflow
  // where it is, so it offers no choice.
  const teamSelection = useCreateTeamSelection(tenantScope.organizationId);

  const { saveGraph, isSaving } = useSaveGraph({
    showToast: true,
    onSuccess,
    teamId: teamSelection.teamId,
  });

  const [{ flowID, flowVersion }] = useQueryStates({
    flowID: parseAsString,
    flowVersion: parseAsInteger,
  });

  // The server saves nothing in an organization whose plan has stopped.
  const { offReason } = useOrgWork(tenantScope.organizationId);
  const isReady =
    offReason === null &&
    (flowID ? tenantScope.isReady : teamSelection.isReady);

  const { data: graph } = useGetV1GetSpecificGraph(
    flowID ?? "",
    flowVersion !== null ? { version: flowVersion } : {},
    {
      query: {
        select: (res) => res.data as GraphModel,
        enabled: !!flowID && tenantScope.isReady,
        queryKey: getTeamScopedQueryKey(
          getGetV1GetSpecificGraphQueryKey(
            flowID ?? "",
            flowVersion !== null ? { version: flowVersion } : {},
          ),
          tenantScope.organizationId,
          tenantScope.teamId,
        ),
        retry: retryUnlessClientError,
      },
      request: getTenantRequestInit(
        tenantScope.organizationId,
        tenantScope.teamId,
        tenantScope.isReady,
      ),
    },
  );

  const form = useForm<SaveableGraphFormValues>({
    resolver: zodResolver(formSchema),
    defaultValues: {
      name: graph?.name ?? "",
      description: graph?.description ?? "",
    },
  });

  const handleSave = useCallback(
    (values: SaveableGraphFormValues) => {
      if (!isReady) return;
      saveGraph(values);
    },
    [isReady, saveGraph],
  );

  // The team may have been picked on another page, so the shortcut's first save
  // shows it before anything is saved there.
  const { hasTeams, teamsFailed } = teamSelection;
  const isPanelOpen = saveControlOpen || forceOpenSave;
  const mustShowTeam = !flowID && !isPanelOpen && (hasTeams || teamsFailed);

  useEffect(() => {
    const handleKeyDown = async (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "s") {
        event.preventDefault();
        if (mustShowTeam && offReason === null) setSaveControlOpen(true);
        else handleSave(form.getValues());
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [handleSave, mustShowTeam, offReason, setSaveControlOpen, form]);

  // One from before teams owned workflows is still its maker's alone.
  const isShared = !!graph?.owner_type && graph.owner_type !== "USER";
  const savedPlace = useWorkPlace(
    isShared
      ? { organizationId: graph.organization_id, teamId: graph.team_id }
      : null,
  );

  useEffect(() => {
    if (graph) {
      form.reset({
        name: graph.name ?? "",
        description: graph.description ?? "",
      });
    }
  }, [graph, form]);

  return {
    form,
    isSaving: isSaving,
    graphVersion: graph?.version,
    handleSave,
    teamSelection: flowID ? null : teamSelection,
    isReady,
    savedLine: flowID && savedPlace ? getSavedLine(savedPlace) : null,
    offReason,
  };
};
