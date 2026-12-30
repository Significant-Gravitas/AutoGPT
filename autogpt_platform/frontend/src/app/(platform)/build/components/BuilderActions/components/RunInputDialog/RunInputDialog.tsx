import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { RJSFSchema } from "@rjsf/utils";
import { uiSchema } from "../../../FlowEditor/nodes/uiSchema";
import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { FormRenderer } from "@/components/renderers/InputRenderer/FormRenderer";
import { useRunInputDialog } from "./useRunInputDialog";
import { CronSchedulerDialog } from "../CronSchedulerDialog/CronSchedulerDialog";
import { useTutorialStore } from "@/app/(platform)/build/stores/tutorialStore";
import { useEffect, useState } from "react";
import {
  CredentialsGroupedView,
  type ProviderChoices,
} from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/CredentialsGroupedView";
import {
  RunPlaceProvider,
  useRunPlace,
} from "@/components/contextual/CredentialsInput/run-place/RunPlaceProvider";
import { Clock01Icon, PlayIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useBuilderTenantScope } from "@/app/(platform)/build/hooks/useBuilderTenantScope";

interface Props {
  isOpen: boolean;
  setIsOpen: (isOpen: boolean) => void;
  purpose: "run" | "schedule";
  graphID?: string;
  graphVersion?: number | null;
}

export function RunInputDialog(props: Props) {
  const { organizationId, teamId } = useBuilderTenantScope();
  return (
    <RunPlaceProvider organizationID={organizationId} teamID={teamId}>
      <RunInputForm {...props} />
    </RunPlaceProvider>
  );
}

function RunInputForm({
  isOpen,
  setIsOpen,
  purpose,
  graphID,
  graphVersion,
}: Props) {
  const place = useRunPlace();
  const hasInputs = useGraphStore((state) => state.hasInputs);
  const hasCredentials = useGraphStore((state) => state.hasCredentials);
  const inputSchema = useGraphStore((state) => state.inputSchema);
  const tenantScope = useBuilderTenantScope();
  // Keep a pending provider with the run form when the dialog content unmounts.
  const providerState = useState<ProviderChoices>({});

  const {
    credentialFields,
    requiredCredentials,
    nodeCredentials,
    stepKeyStates,
    restoreStepKeys,
    clearedFields,
    canRun,
    handleManualRun,
    handleInputChange,
    openCronSchedulerDialog,
    setOpenCronSchedulerDialog,
    inputValues,
    credentialValues,
    handleCredentialFieldChange,
    handleAutoSelectCredential,
    isExecutingGraph,
  } = useRunInputDialog({
    isOpen,
    setIsOpen,
    graphID,
    graphVersion,
    purpose,
    providerChoices: providerState[0],
  });

  const lacksConnection =
    place !== null &&
    [...requiredCredentials].some((field) => !credentialValues[field]?.id);

  // Tutorial integration - track input values for the tutorial
  const setTutorialInputValues = useTutorialStore(
    (state) => state.setTutorialInputValues,
  );
  const isTutorialRunning = useTutorialStore(
    (state) => state.isTutorialRunning,
  );

  // Update tutorial store when input values change
  useEffect(() => {
    if (isTutorialRunning) {
      setTutorialInputValues(inputValues);
    }
  }, [inputValues, isTutorialRunning, setTutorialInputValues]);

  return (
    <>
      <Dialog
        title={purpose === "run" ? "Run Workflow" : "Schedule Run"}
        controlled={{
          isOpen,
          set: setIsOpen,
        }}
        styling={{ maxWidth: "700px", minWidth: "700px" }}
      >
        <Dialog.Content>
          <div
            className="grid gap-6 p-1 md:grid-cols-[1fr_auto] md:gap-10"
            data-id="run-input-dialog-content"
          >
            <div className="space-y-6">
              {/* Credentials Section */}
              {hasCredentials() && credentialFields.length > 0 && (
                <div data-id="run-input-credentials-section">
                  <div className="mb-4">
                    <Text variant="h4">
                      {place ? "Connections" : "Credentials"}
                    </Text>
                    {place ? (
                      <Text variant="body" tone="secondary">
                        {purpose === "schedule" ? "Each run" : "This run"} uses
                        these connections.
                      </Text>
                    ) : null}
                  </div>
                  <div className="px-2" data-id="run-input-credentials-form">
                    <CredentialsGroupedView
                      providerState={providerState}
                      credentialFields={credentialFields}
                      requiredCredentials={requiredCredentials}
                      inputCredentials={credentialValues}
                      inputValues={inputValues}
                      onCredentialChange={handleCredentialFieldChange}
                      onAutoSelect={handleAutoSelectCredential}
                      nodeCredentials={nodeCredentials}
                      stepKeyStates={stepKeyStates}
                      restoreStepKeys={restoreStepKeys}
                      clearedFields={clearedFields}
                    />
                  </div>
                </div>
              )}

              {/* Inputs Section */}
              {hasInputs() && (
                <div data-id="run-input-inputs-section">
                  <div className="mb-4">
                    <Text variant="h4">Inputs</Text>
                  </div>
                  <div data-id="run-input-inputs-form">
                    <FormRenderer
                      jsonSchema={inputSchema as RJSFSchema}
                      handleChange={(v) => handleInputChange(v.formData)}
                      uiSchema={uiSchema}
                      initialValues={{}}
                      formContext={{
                        showHandles: false,
                        size: "large",
                        organizationId: tenantScope.organizationId,
                        teamId: tenantScope.teamId,
                      }}
                    />
                  </div>
                </div>
              )}
            </div>

            <div
              className="flex flex-col items-stretch justify-start md:items-end"
              data-id="run-input-actions-section"
            >
              {purpose === "run" && (
                <Button
                  variant="primary"
                  size="large"
                  className="group h-fit min-w-0 px-10"
                  onClick={handleManualRun}
                  disabled={!canRun}
                  loading={isExecutingGraph}
                  disabled={lacksConnection}
                  data-id="run-input-manual-run-button"
                >
                  {!isExecutingGraph && (
                    <Icon
                      icon={PlayIcon}
                      motion="transform"
                      className="size-5 group-hover:scale-110"
                    />
                  )}
                  <Text
                    variant="body"
                    weight="semibold"
                    leading="5"
                    as="span"
                    tone="inherit"
                  >
                    Manual Run
                  </Text>
                </Button>
              )}
              {purpose === "schedule" && (
                <Button
                  variant="primary"
                  size="large"
                  className="group h-fit min-w-0 px-10"
                  onClick={() => setOpenCronSchedulerDialog(true)}
                  disabled={lacksConnection}
                  data-id="run-input-schedule-button"
                >
                  <Icon
                    icon={Clock01Icon}
                    motion="transform"
                    className="size-5 group-hover:scale-110"
                  />
                  <Text
                    variant="body"
                    weight="semibold"
                    leading="5"
                    as="span"
                    tone="inherit"
                  >
                    Schedule Run
                  </Text>
                </Button>
              )}
            </div>
          </div>
        </Dialog.Content>
      </Dialog>
      <CronSchedulerDialog
        open={openCronSchedulerDialog}
        setOpen={setOpenCronSchedulerDialog}
        inputs={inputValues}
        credentials={credentialValues}
      />
    </>
  );
}
