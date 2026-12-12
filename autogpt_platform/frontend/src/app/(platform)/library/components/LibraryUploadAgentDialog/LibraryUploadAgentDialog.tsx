"use client";
import { Button } from "@/components/atoms/Button/Button";
import { FileInput } from "@/components/atoms/FileInput/FileInput";
import { Input } from "@/components/atoms/Input/Input";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormMessage,
} from "@/components/molecules/Form/Form";
import { z } from "zod";
import { useLibraryUploadAgentDialog } from "./useLibraryUploadAgentDialog";
import { Upload03Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamPicker } from "@/components/contextual/TeamPicker/TeamPicker";
import { CreateSurface } from "@/components/contextual/TeamPicker/helpers";

export const uploadAgentFormSchema = z.object({
  agentFile: z.string().min(1, "Workflow file is required"),
  agentName: z.string().min(1, "Workflow name is required"),
  agentDescription: z.string(),
});

export default function LibraryUploadAgentDialog() {
  const {
    onSubmit,
    isUploading,
    isOpen,
    setIsOpen,
    form,
    agentObject,
    teamId,
    setTeamId,
    hasTeams,
    isReady,
  } = useLibraryUploadAgentDialog();

  return (
    <Dialog
      title="Upload Workflow"
      styling={{ maxWidth: "30rem" }}
      controlled={{
        isOpen,
        set: setIsOpen,
      }}
      onClose={() => {
        setIsOpen(false);
      }}
    >
      <Dialog.Trigger>
        <Button
          data-testid="upload-agent-button"
          variant="primary"
          className="h-[2.78rem] w-full md:w-[12rem]"
          size="small"
        >
          <Icon icon={Upload03Icon} width={18} height={18} />
          <span>Upload workflow</span>
        </Button>
      </Dialog.Trigger>
      <Dialog.Content>
        <Form
          form={form}
          onSubmit={onSubmit}
          className="mx-1 flex flex-col justify-center"
        >
          <FormField
            control={form.control}
            name="agentName"
            render={({ field }) => (
              <FormItem>
                <FormControl>
                  <Input
                    {...field}
                    id={field.name}
                    label="Workflow name"
                    className="w-full"
                  />
                </FormControl>
                <FormMessage />
              </FormItem>
            )}
          />

          <FormField
            control={form.control}
            name="agentDescription"
            render={({ field }) => (
              <FormItem>
                <FormControl>
                  <Input
                    {...field}
                    id={field.name}
                    label="Workflow description"
                    type="textarea"
                    className="w-full"
                  />
                </FormControl>
                <FormMessage />
              </FormItem>
            )}
          />

          <FormField
            control={form.control}
            name="agentFile"
            render={({ field }) => (
              <FormItem>
                <FormControl>
                  <FileInput
                    mode="base64"
                    value={field.value}
                    onChange={field.onChange}
                    accept=".json,application/json"
                    placeholder="Workflow file"
                    maxFileSize={10 * 1024 * 1024}
                    showStorageNote={false}
                    className="mt-4 mb-8"
                  />
                </FormControl>
                <FormMessage />
              </FormItem>
            )}
          />

          <TeamPicker
            surfaceKey={CreateSurface.LibraryUpload}
            hasTeams={hasTeams}
            value={teamId}
            onChange={setTeamId}
            wrapperClassName="!mb-4"
          />

          <Button
            type="submit"
            variant="primary"
            className="min-w-[18rem]"
            disabled={!agentObject || isUploading || !isReady}
          >
            {isUploading ? (
              <div className="flex items-center gap-2">
                <LoadingSpinner size="small" />
                <span>Uploading...</span>
              </div>
            ) : (
              "Upload"
            )}
          </Button>
        </Form>
      </Dialog.Content>
    </Dialog>
  );
}
