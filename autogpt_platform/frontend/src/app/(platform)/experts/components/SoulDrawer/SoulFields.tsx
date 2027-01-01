import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { Input } from "@/components/atoms/Input/Input";

interface Props {
  soul: ExpertSoulUpdate;
  updateField: (field: keyof ExpertSoulUpdate, value: string) => void;
}

export function SoulFields({ soul, updateField }: Props) {
  return (
    <div className="space-y-1">
      <Input
        id="soul-name"
        label="Name"
        labelVariant="small"
        // oxlint-disable-next-line design-system/no-restyle -- Input has no label tone prop (src/components is P9's)
        labelClassName="!text-foreground-body"
        value={soul.name}
        maxLength={100}
        required
        onChange={(event) => updateField("name", event.target.value)}
      />
      <Input
        id="soul-identity"
        label="Identity and personality"
        labelVariant="small"
        // oxlint-disable-next-line design-system/no-restyle -- Input has no label tone prop (src/components is P9's)
        labelClassName="!text-foreground-body"
        type="textarea"
        rows={6}
        value={soul.identity}
        maxLength={10000}
        required
        onChange={(event) => updateField("identity", event.target.value)}
      />
      <Input
        id="soul-voice"
        label="Voice"
        labelVariant="small"
        // oxlint-disable-next-line design-system/no-restyle -- Input has no label tone prop (src/components is P9's)
        labelClassName="!text-foreground-body"
        type="textarea"
        rows={3}
        value={soul.voice_preferences}
        maxLength={4000}
        placeholder="How should this expert sound?"
        onChange={(event) =>
          updateField("voice_preferences", event.target.value)
        }
      />
      <Input
        id="soul-boundaries"
        label="Boundaries"
        labelVariant="small"
        // oxlint-disable-next-line design-system/no-restyle -- Input has no label tone prop (src/components is P9's)
        labelClassName="!text-foreground-body"
        type="textarea"
        rows={4}
        value={soul.boundaries}
        maxLength={4000}
        placeholder="What should this expert avoid or ask about first?"
        onChange={(event) => updateField("boundaries", event.target.value)}
      />
    </div>
  );
}
