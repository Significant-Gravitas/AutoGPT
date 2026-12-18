import { Select } from "@/components/atoms/Select/Select";
import { CredentialsInput } from "@/components/contextual/CredentialsInput/CredentialsInput";
import { toDisplayName } from "@/providers/agent-credentials/helper";
import { type ComponentProps, useId, useState } from "react";
import { ProviderKeyNotice } from "./ProviderKeyNotice";

type Props = ComponentProps<typeof CredentialsInput> & {
  providerLabel?: string;
  usesStepKeys?: boolean;
  clearOnProviderChange: "always" | "if-selected";
  initialProvider?: string;
  onProviderChange?: (provider: string) => void;
};

export function RunCredentialField({
  providerLabel,
  usesStepKeys,
  clearOnProviderChange,
  initialProvider,
  onProviderChange,
  ...props
}: Props) {
  const id = useId();
  const [choice, setChoice] = useState<string>();
  const providers = props.schema.credentials_provider;
  const selected = props.selectedCredentials?.provider;
  if (providers.length <= 1) return <CredentialsInput {...props} />;

  const provider = [selected, choice, initialProvider].find(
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
          if (onProviderChange) onProviderChange(next);
          else setChoice(next);
          if (selected || clearOnProviderChange === "always") {
            props.onSelectCredentials(undefined);
          }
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
