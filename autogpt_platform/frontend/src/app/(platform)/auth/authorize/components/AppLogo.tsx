import type { OAuthApplicationPublicInfo } from "@/app/api/__generated__/models/oAuthApplicationPublicInfo";
import { Icon } from "@/components/atoms/Icon/Icon";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";
import { cn } from "@/lib/utils";
import { Image01Icon } from "@hugeicons/core-free-icons";
import { verifiedClientLogo } from "../helpers";

interface Props {
  app: OAuthApplicationPublicInfo;
}

export function AppLogo({ app }: Props) {
  const label = `${app.name} logo`;
  const verifiedLogo = verifiedClientLogo(app);

  return (
    <div
      className={cn(
        "mb-4 flex size-16 items-center justify-center overflow-hidden rounded-xl border",
        verifiedLogo && !app.logo_url ? "bg-surface" : "bg-surface-hover",
      )}
    >
      {app.logo_url ? (
        // eslint-disable-next-line @next/next/no-img-element -- an OAuth app logo can come from any host, which next/image only loads from listed ones
        <img
          src={app.logo_url}
          alt={label}
          className="h-full w-full object-cover"
        />
      ) : verifiedLogo ? (
        <IntegrationLogo
          provider={verifiedLogo.provider}
          alt={label}
          size={verifiedLogo.fillsTile ? 64 : 40}
        />
      ) : (
        <Icon icon={Image01Icon} tone="subtle" className="h-8 w-8" />
      )}
    </div>
  );
}
