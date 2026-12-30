import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { ORGANIZATION_NAME_MAX_LENGTH } from "../CustomerSetups/helpers";
import { DestinationPicker } from "../SetupFixes/components/DestinationPicker";
import { describeNewOne } from "../SetupFixes/newOne";
import type { useNewPlace } from "./useNewPlace";

interface Props {
  place: ReturnType<typeof useNewPlace>;
  disabled: boolean;
}

export function NewPlace({ place, disabled }: Props) {
  const { destination } = place;
  const name = destination?.kind === "new" ? destination.name : "";

  return (
    <div className="flex flex-col gap-2">
      {place.options.length > 0 ? (
        <>
          <Text variant="body" weight="medium">
            Which organization?
          </Text>
          <DestinationPicker
            organizations={place.options}
            value={destination}
            onChange={place.choose}
            newNote={describeNewOne(place.owned.length)}
            disabled={disabled}
          />
        </>
      ) : (
        <Input
          id="setup-new-organization"
          label="Organization"
          labelVariant="body"
          size="small"
          textSize="body-lg"
          autoComplete="off"
          maxLength={ORGANIZATION_NAME_MAX_LENGTH}
          placeholder="Acme"
          value={name}
          disabled={disabled}
          onChange={(event) =>
            place.choose({ kind: "new", name: event.target.value })
          }
          wrapperClassName="!mb-0"
        />
      )}
      {place.isNameUsed ? (
        <Text variant="small" weight="medium" tone="error">
          {`They already have an organization called ${name.trim()}, so this one needs another name.`}
        </Text>
      ) : destination?.kind === "new" && !name.trim() ? (
        <Text variant="small" tone="muted">
          {`They own ${place.owned.join(", ")} already, so this one needs a name.`}
        </Text>
      ) : null}
    </div>
  );
}
