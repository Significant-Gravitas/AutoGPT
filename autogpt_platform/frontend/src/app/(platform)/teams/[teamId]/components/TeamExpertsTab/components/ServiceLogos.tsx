import { Text } from "@/components/atoms/Text/Text";
import { serviceLabelFromIcon } from "@/components/contextual/IntegrationsPanel/helpers";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";

const SHOWN = 5;

interface Props {
  providers: string[];
}

/** The services an expert may use now, as their logos. */
export function ServiceLogos({ providers }: Props) {
  if (providers.length === 0) return null;
  const hidden = providers.slice(SHOWN);
  return (
    <span className="flex items-center gap-1.5">
      {providers.slice(0, SHOWN).map((provider) => (
        <span
          key={provider}
          className="flex size-6 shrink-0 items-center justify-center rounded-md border border-separator bg-surface"
        >
          <IntegrationLogo
            provider={provider}
            alt={serviceLabelFromIcon(provider)}
            size={14}
          />
        </span>
      ))}
      {hidden.length > 0 ? (
        <Text as="span" variant="small" tone="secondary">
          <span aria-hidden>+{hidden.length}</span>
          <span className="sr-only">
            {hidden.map(serviceLabelFromIcon).join(", ")}
          </span>
        </Text>
      ) : null}
    </span>
  );
}
