import { Select } from "@/components/atoms/Select/Select";
import { CredentialsInput } from "@/components/contextual/CredentialsInput/CredentialsInput";
import { toDisplayName } from "@/providers/agent-credentials/helper";
import { type ComponentProps, useId, useState } from "react";
import { ProviderKeyNotice } from "./ProviderKeyNotice";

type Props = ComponentProps<typeof CredentialsInput> & {
  initialProvider?: string;
  onProviderChange?: (provider: string) => void;
};

export function RunCredentialField({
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
        placeholder="Choose a provider"
        options={providers.map((value) => ({
          value,
          label: toDisplayName(value),
        }))}
        value={provider ?? ""}
        onValueChange={(next) => {
          if (next === provider) return;
          if (onProviderChange) {
            onProviderChange(next);
            if (!selected) return;
          } else {
            // An empty template field may still be waiting for a saved
            // step key. Record the edit so that key cannot replace it.
            setChoice(next);
          }
          props.onSelectCredentials(undefined);
        }}
      />
      {provider ? (
        <CredentialsInput
          {...props}
          key={provider}
          schema={{ ...props.schema, credentials_provider: [provider] }}
        />
      ) : (
        <ProviderKeyNotice
          providers={providers}
          isOptional={!!props.isOptional}
        />
      )}
    </div>
  );
}
