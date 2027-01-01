import { FormProvider } from "react-hook-form";
import { Card, CardContent, CardFooter } from "@/components/atoms/Card/Card";
import { FormField } from "@/components/molecules/Form/Form";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { TeamActionButton } from "@/components/contextual/TeamPicker/TeamActionButton";
import { Text } from "@/components/atoms/Text/Text";
import { useControlPanelStore } from "../../../stores/controlPanelStore";
import { OffFrame } from "../../BuilderActions/components/OffFrame";
import { ControlPanelButton } from "../ControlPanelButton";
import { useNewSaveControl } from "./useNewSaveControl";
import { FloppyDiskIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

export const NewSaveControl = () => {
  const {
    form,
    isSaving,
    graphVersion,
    handleSave,
    teamSelection,
    isReady,
    savedLine,
    offReason,
  } = useNewSaveControl();
  const { saveControlOpen, setSaveControlOpen, forceOpenSave } =
    useControlPanelStore();

  return (
    <Popover
      onOpenChange={(open) => {
        if (!forceOpenSave || open) {
          setSaveControlOpen(open);
        }
      }}
      open={forceOpenSave ? true : saveControlOpen}
    >
      <Tooltip delayDuration={100}>
        <TooltipTrigger asChild>
          <OffFrame isOff={offReason !== null}>
            <PopoverTrigger asChild>
              <ControlPanelButton
                aria-label="Save"
                data-id="save-control-popover-trigger"
                data-testid="save-control-save-button"
                selected={saveControlOpen}
                className="w-full rounded-none disabled:pointer-events-none"
                disabled={offReason !== null}
              >
                <Icon icon={FloppyDiskIcon} className="size-5" aria-hidden />
              </ControlPanelButton>
            </PopoverTrigger>
          </OffFrame>
        </TooltipTrigger>
        <TooltipContent side="right">{offReason ?? "Save"}</TooltipContent>
      </Tooltip>
      <PopoverContent
        side="right"
        sideOffset={15}
        collisionPadding={8}
        align="start"
        data-id="save-control-popover-content"
        className="w-96 max-w-(--radix-popover-content-available-width) rounded-xlarge border-border-base text-foreground-base"
      >
        <Card variant="outlined" className="border-none">
          <FormProvider {...form}>
            <form onSubmit={form.handleSubmit(handleSave)}>
              <CardContent className="p-0">
                <div className="space-y-3">
                  <FormField
                    control={form.control}
                    name="name"
                    render={({ field }) => (
                      <Input
                        id="name"
                        label="Name"
                        size="small"
                        placeholder="Enter your workflow name"
                        data-id="save-control-name-input"
                        data-testid="save-control-name-input"
                        maxLength={100}
                        wrapperClassName="!mb-0"
                        {...field}
                      />
                    )}
                  />

                  <FormField
                    control={form.control}
                    name="description"
                    render={({ field }) => (
                      <Input
                        id="description"
                        size="small"
                        label="Description"
                        placeholder="Your workflow description"
                        data-id="save-control-description-input"
                        data-testid="save-control-description-input"
                        maxLength={500}
                        wrapperClassName="!mb-0"
                        {...field}
                      />
                    )}
                  />

                  {graphVersion && (
                    <Input
                      id="version"
                      placeholder="Version"
                      size="small"
                      value={graphVersion || "-"}
                      disabled
                      data-testid="save-control-version-output"
                      data-tutorial-id="save-control-version-output"
                      label="Version"
                      wrapperClassName="!mb-0"
                    />
                  )}
                </div>
              </CardContent>
              {/* TODO: Add a cron schedule button */}
              <CardFooter className="mt-3 flex flex-col items-stretch gap-2 p-0">
                {offReason ? (
                  <ReadOnlyReasonTooltip reason={offReason}>
                    <Button
                      type="button"
                      size="small"
                      className="w-full"
                      disabled
                    >
                      Save workflow
                    </Button>
                  </ReadOnlyReasonTooltip>
                ) : teamSelection ? (
                  <TeamActionButton
                    action="save"
                    selection={teamSelection}
                    isBusy={isSaving}
                    isDisabled={false}
                    size="small"
                    data-id="save-control-save-agent"
                    data-testid="save-control-save-agent-button"
                  />
                ) : (
                  <Button
                    variant="primary"
                    type="submit"
                    size="small"
                    className="w-full"
                    data-id="save-control-save-agent"
                    data-testid="save-control-save-agent-button"
                    disabled={isSaving || !isReady}
                    loading={isSaving}
                  >
                    Save workflow
                  </Button>
                )}
                {savedLine && (
                  <Text
                    variant="small"
                    tone="secondary"
                    className="text-center break-words"
                  >
                    {savedLine}
                  </Text>
                )}
              </CardFooter>
            </form>
          </FormProvider>
        </Card>
      </PopoverContent>
    </Popover>
  );
};
