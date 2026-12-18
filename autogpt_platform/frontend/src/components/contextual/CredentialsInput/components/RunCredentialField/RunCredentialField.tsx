import { Select } from "@/components/atoms/Select/Select";
import { CredentialsInput } from "@/components/contextual/CredentialsInput/CredentialsInput";
import { toDisplayName } from "@/providers/agent-credentials/helper";
import { type ComponentProps, useId } from "react";
import { ProviderKeyNotice } from "./ProviderKeyNotice";

type Props = ComponentProps<typeof CredentialsInput> & {
  providerLabel?: string;
  usesStepKeys?: boolean;
  fallbackProvider?: string;
  onProviderChange: (provider: string) => void;
};

export function RunCredentialField({
  providerLabel,
  usesStepKeys,
  fallbackProvider,
  onProviderChange,
  ...props
}: Props) {
  const id = useId();
  const providers = props.schema.credentials_provider;
  const selected = props.selectedCredentials?.provider;
  if (providers.length <= 1) return <CredentialsInput {...props} />;

  const provider = [selected, fallbackProvider].find(
    (name) => name && providers.includes(name),
  );

  return (
    <div className="space-y-2">
      <Select
        id={id}
        label="Provider"
        aria-label={providerLabel}
        placeholder={usesStepKeys ? "Use saved step keys" : "Choose a provider"}
        options={providers.map((value) => ({
          value,
          label: toDisplayName(value),
        }))}
        value={provider ?? ""}
        onValueChange={(next) => {
          if (next === provider) return;
          onProviderChange(next);
        }}
      />
      {provider ? (
        <CredentialsInput
          {...props}
          key={provider}
          schema={{ ...props.schema, credentials_provider: [provider] }}
        />
      ) : usesStepKeys ? null : (
        <ProviderKeyNotice
          providers={providers}
          isOptional={!!props.isOptional}
        />
      )}
    </div>
  );
}
