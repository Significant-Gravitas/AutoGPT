import { Button } from "@/components/atoms/Button/Button";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { CredentialsInput } from "@/components/contextual/CredentialsInput/CredentialsInput";
import { toDisplayName } from "@/providers/agent-credentials/helper";
import { type ComponentProps, useId } from "react";
import { ProviderKeyNotice } from "./ProviderKeyNotice";

type Props = ComponentProps<typeof CredentialsInput> & {
  providerLabel?: string;
  usesStepKeys?: boolean;
  onRestoreStepKeys?: () => void;
  incomplete?: boolean;
  waitingForKeys?: boolean;
  fallbackProvider?: string;
  onProviderChange: (provider: string) => void;
};

// Not a provider name: the option that puts back each step's saved key.
const STEP_KEYS_OPTION = "__step_keys__";

export function RunCredentialField({
  providerLabel,
  usesStepKeys,
  onRestoreStepKeys,
  incomplete,
  waitingForKeys,
  fallbackProvider,
  onProviderChange,
  ...props
}: Props) {
  const id = useId();
  const providers = props.schema.credentials_provider;
  const selected = props.selectedCredentials?.provider;
  if (providers.length <= 1) {
    if (!usesStepKeys && !onRestoreStepKeys)
      return <CredentialsInput {...props} />;
    // The picker hides its title while the steps' keys are used, as it would
    // mark the field required; name the field here so several stay apart.
    const fieldName =
      props.schema.title ||
      (providers[0] ? `${toDisplayName(providers[0])} credentials` : "");
    return (
      <div className="space-y-2">
        {usesStepKeys ? (
          <Text variant="body-sm" role="status">
            {fieldName
              ? `Using saved step keys for ${fieldName}.`
              : "Using saved step keys."}{" "}
            Choose a key to override them.
          </Text>
        ) : (
          <Button type="button" variant="secondary" onClick={onRestoreStepKeys}>
            Use saved step keys
          </Button>
        )}
        <CredentialsInput
          {...props}
          showTitle={!usesStepKeys}
          autoSelect={false}
        />
      </div>
    );
  }

  const provider = [selected, fallbackProvider].find(
    (name) => name && providers.includes(name),
  );
  const options = providers.map((value) => ({
    value,
    label: toDisplayName(value, { distinct: true }),
  }));
  if (onRestoreStepKeys) {
    options.unshift({ value: STEP_KEYS_OPTION, label: "Use saved step keys" });
  }

  return (
    <div className="space-y-2">
      <Select
        id={id}
        label="Provider"
        aria-label={providerLabel}
        placeholder={usesStepKeys ? "Use saved step keys" : "Choose a provider"}
        options={options}
        value={provider ?? ""}
        onValueChange={(next) => {
          if (next === provider) return;
          if (onRestoreStepKeys && next === STEP_KEYS_OPTION) {
            onRestoreStepKeys();
            return;
          }
          onProviderChange(next);
        }}
      />
      {provider ? (
        <CredentialsInput
          {...props}
          key={provider}
          schema={{ ...props.schema, credentials_provider: [provider] }}
        />
      ) : usesStepKeys || waitingForKeys ? null : incomplete ? (
        <Text variant="body-sm" role="status">
          Some steps have no usable saved key. Choose a provider and key for
          this run.
        </Text>
      ) : (
        <ProviderKeyNotice
          providers={providers}
          isOptional={!!props.isOptional}
        />
      )}
    </div>
  );
}
