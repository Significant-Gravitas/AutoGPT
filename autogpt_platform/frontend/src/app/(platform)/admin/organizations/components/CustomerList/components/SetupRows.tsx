import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { getSetupName, type SetupFix } from "../../CustomerSetups/states";
import { matchesSearch, type SetupTabID, TABS } from "../helpers";
import { CustomerRow } from "./CustomerRow";
import { FailedRow, ListHeader, LoadingRows, MoreRow } from "./ListParts";

interface Props {
  tab: SetupTabID;
  /** The tab's own, in its order; undefined until they load. */
  setups: PendingCustomerSetup[] | undefined;
  isError: boolean;
  onRetry: () => void;
  search: string;
  limit: number;
  onMore: () => void;
  newSetupID?: string;
  onOpen: (setup: PendingCustomerSetup) => void;
  onFix: (setup: PendingCustomerSetup, fix: SetupFix) => void;
  onSetUp: () => void;
}

export function SetupRows({
  tab,
  setups,
  isError,
  onRetry,
  search,
  limit,
  onMore,
  newSetupID,
  onOpen,
  onFix,
  onSetUp,
}: Props) {
  const isSearching = search.trim() !== "";
  const found = (setups ?? []).filter(
    (setup) =>
      !isSearching || matchesSearch(search, getSetupName(setup), setup.email),
  );

  return (
    <>
      {found.length > 0 ? (
        <ListHeader columns={["Customer", "State", "Plan", "Last day"]} />
      ) : null}
      <ul className="divide-y divide-separator">
        {isError ? (
          <FailedRow onRetry={onRetry}>
            {"Couldn't load the setups that are waiting."}
          </FailedRow>
        ) : null}
        {!setups && !isError ? <LoadingRows /> : null}
        {found.slice(0, limit).map((setup) => (
          <CustomerRow
            key={setup.id}
            setup={setup}
            isNew={setup.id === newSetupID}
            onOpen={() => onOpen(setup)}
            onFix={(fix) => onFix(setup, fix)}
          />
        ))}
        <MoreRow hidden={found.length - limit} onMore={onMore} />
        {setups && found.length === 0 ? (
          <li className="px-4 py-4">
            <Text variant="body" tone="secondary">
              {isSearching
                ? "No company matches that."
                : TABS.find(({ id }) => id === tab)?.nothing}
              {tab === "all" && !isSearching ? (
                <>
                  {" "}
                  <Button variant="link" size="inline" onClick={onSetUp}>
                    Set up the first one.
                  </Button>
                </>
              ) : null}
            </Text>
          </li>
        ) : null}
        {tab === "waiting" && found.length > 0 ? (
          <li className="px-4 py-3">
            <Text variant="small" tone="muted">
              A setup waits until they sign up, or you cancel it.
            </Text>
          </li>
        ) : null}
      </ul>
    </>
  );
}
