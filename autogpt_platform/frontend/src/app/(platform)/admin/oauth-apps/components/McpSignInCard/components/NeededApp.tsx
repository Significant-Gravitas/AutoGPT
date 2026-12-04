import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import type { MCPSignInCheck } from "@/app/api/__generated__/models/mCPSignInCheck";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { CheckList } from "../../CheckList";

interface Props {
  check: MCPSignInCheck;
  onRegister: (scopes: APIKeyPermission[]) => void;
}

export function NeededApp({ check, onRegister }: Props) {
  const notes = check.notes ?? [];

  return (
    <>
      {notes.length > 0 ? (
        <CheckList
          title="The nearest app, and what stops it:"
          items={notes}
          tone="secondary"
        />
      ) : null}
      <div className="flex flex-col items-start gap-2">
        <Text variant="body" weight="medium" tone="body">
          {check.self_registration
            ? "A client that sends people back to a website can't register itself. It needs an app that is allowed all of these permissions:"
            : "An app for MCP clients has to be allowed all of these permissions:"}
        </Text>
        <ul
          aria-label="Permissions MCP clients ask for"
          className="flex flex-wrap gap-1"
        >
          {check.scopes.map((scope) => (
            <li key={scope}>
              <Badge variant="outline" size="tiny-normal">
                <span className="font-mono">{scope}</span>
              </Badge>
            </li>
          ))}
        </ul>
        <Button
          variant="primary"
          size="small"
          onClick={() => onRegister(check.scopes)}
        >
          Register an app for MCP clients
        </Button>
      </div>
    </>
  );
}
