import type { ReactNode } from "react";

import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { Text } from "@/components/atoms/Text/Text";
import {
  serviceIcon,
  serviceName,
} from "@/components/contextual/IntegrationsPanel/helpers";
import { IntegrationLogo } from "@/components/molecules/IntegrationLogo/IntegrationLogo";

interface Props {
  connection: Pick<
    SharedCredentialMeta,
    "provider" | "service" | "service_name" | "service_icon"
  >;
  /** In place of the service's name. */
  title?: string;
  detail: string;
  /** A second grey line, such as which routines use it. */
  note?: string | null;
  /** Beside the name, such as "Quinn needs it". */
  mark?: ReactNode;
  /** At the end of the row, such as a switch or its three dots. */
  children?: ReactNode;
}

/** A connection a team or an organization owns: the service, then which
 *  account it is and who uses it. */
export function ConnectionRow({
  connection,
  title,
  detail,
  note,
  mark,
  children,
}: Props) {
  const name = title ?? serviceName(connection);
  return (
    <li aria-label={name} className="flex items-center gap-3 p-3">
      <span
        aria-hidden
        className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-separator bg-surface"
      >
        <IntegrationLogo provider={serviceIcon(connection)} size={20} />
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="flex min-w-0 flex-wrap items-center gap-x-2">
          <Text
            as="span"
            variant="body"
            weight="medium"
            tone="primary"
            className="truncate"
          >
            {name}
          </Text>
          {mark}
        </span>
        <Text
          as="span"
          variant="small"
          tone="secondary"
          className="break-words"
        >
          {detail}
        </Text>
        {note ? (
          <Text
            as="span"
            variant="small"
            tone="secondary"
            className="break-words"
          >
            {note}
          </Text>
        ) : null}
      </span>
      {children}
    </li>
  );
}
