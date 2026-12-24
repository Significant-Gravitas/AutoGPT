import { FormProvider } from "react-hook-form";
import { FormDescription, FormField } from "@/components/molecules/Form/Form";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { toDateTimeLocalValue } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/components/DetailView/schema";
import {
  BlockIOCredentialsSubSchema,
  CredentialsMetaInput,
} from "@/lib/autogpt-server-api/types";
import { getApiKeyWording } from "../../helpers";
import { ApiKeyHelpLink } from "./ApiKeyHelpLink";
import { useAPIKeyCredentialsModal } from "./useAPIKeyCredentialsModal";

type Props = {
  schema: BlockIOCredentialsSubSchema;
  open: boolean;
  onClose: () => void;
  onCredentialsCreate: (creds: CredentialsMetaInput) => void;
  siblingInputs?: Record<string, any>;
};

export function APIKeyCredentialsModal({
  schema,
  open,
  onClose,
  onCredentialsCreate,
  siblingInputs,
}: Props) {
  const {
    form,
    isLoading,
    isSubmitting,
    supportsApiKey,
    providerName,
    schemaDescription,
    onSubmit,
  } = useAPIKeyCredentialsModal({ schema, siblingInputs, onCredentialsCreate });

  if (isLoading || !supportsApiKey) {
    return null;
  }

  const wording = getApiKeyWording(schema.credentials_provider?.[0]);

  return (
    <Dialog
      title={`Add new ${wording.lower} for ${providerName ?? ""}`}
      controlled={{
        isOpen: open,
        set: (isOpen) => {
          if (!isOpen) onClose();
        },
      }}
      onClose={onClose}
      styling={{
        maxWidth: "25rem",
      }}
    >
      <Dialog.Content>
        {schemaDescription && (
          <Text
            variant="body"
            leading="5"
            as="p"
            tone="secondary"
            className="mb-4"
          >
            {schemaDescription}
          </Text>
        )}

        <ApiKeyHelpLink wording={wording} className="mb-4" />

        <FormProvider {...form}>
          <form
            onSubmit={form.handleSubmit(onSubmit)}
            className="space-y-2 px-2"
          >
            <FormField
              control={form.control}
              name="title"
              render={({ field }) => (
                <Input
                  id="title"
                  label="Name"
                  type="text"
                  placeholder={`Enter a name for this ${wording.title}...`}
                  {...field}
                />
              )}
            />
            <FormField
              control={form.control}
              name="apiKey"
              render={({ field }) => (
                <>
                  <Input
                    id="apiKey"
                    label={wording.title}
                    type="password"
                    placeholder={`Enter ${wording.title}...`}
                    hint={
                      schema.credentials_scopes ? (
                        <FormDescription size="body-sm">
                          Required scope(s) for this block:{" "}
                          {schema.credentials_scopes?.map((s, i, a) => (
                            <span key={i}>
                              <Text
                                variant="small"
                                weight="bold"
                                mono
                                leading="4"
                                as="code"
                                tone="inherit"
                              >
                                {s}
                              </Text>
                              {i < a.length - 1 && ", "}
                            </span>
                          ))}
                        </FormDescription>
                      ) : null
                    }
                    {...field}
                  />
                </>
              )}
            />

            <FormField
              control={form.control}
              name="expiresAt"
              render={({ field, fieldState }) => (
                <Input
                  id="expiresAt"
                  label="Expiration Date"
                  type="datetime-local"
                  placeholder="Select expiration date..."
                  value={field.value}
                  error={fieldState.error?.message}
                  min={toDateTimeLocalValue(new Date())}
                  onChange={(e) => field.onChange(e.target.value)}
                  onBlur={field.onBlur}
                  name={field.name}
                />
              )}
            />
            <Button
              type="submit"
              className="min-w-68"
              loading={isSubmitting}
              disabled={isSubmitting}
            >
              Add {wording.title}
            </Button>
          </form>
        </FormProvider>
      </Dialog.Content>
    </Dialog>
  );
}
