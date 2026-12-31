"use client";

import type { OrgAccessGrantInfo } from "@/app/api/__generated__/models/orgAccessGrantInfo";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { useState } from "react";
import type { SetupFix } from "../CustomerSetups/states";
import { NoPlanRows } from "./components/NoPlanRows";
import { SetupRows } from "./components/SetupRows";
import {
  isTabID,
  putFirst,
  ROWS_AT_A_TIME,
  sortIntoTabs,
  type TabID,
  TABS,
} from "./helpers";
import { useNoPlanAccounts } from "./useNoPlanAccounts";

interface Props {
  /** Undefined until they load. */
  setups: PendingCustomerSetup[] | undefined;
  isError: boolean;
  onRetry: () => void;
  tab: TabID;
  onTabChange: (tab: TabID) => void;
  onOpen: (setup: PendingCustomerSetup) => void;
  onFix: (setup: PendingCustomerSetup, fix: SetupFix) => void;
  onSetUp: (email?: string) => void;
  onTurnOn: () => void;
  onTurnOff: (grant: OrgAccessGrantInfo) => void;
  /** The one just saved: first and marked while its receipt is open. */
  newSetupID?: string;
}

export function CustomerList({
  setups,
  isError,
  onRetry,
  tab,
  onTabChange,
  onOpen,
  onFix,
  onSetUp,
  onTurnOn,
  onTurnOff,
  newSetupID,
}: Props) {
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(ROWS_AT_A_TIME);
  // Its accounts load when the tab is first opened, and its count stays then.
  const [wasNoPlanOpen, setWasNoPlanOpen] = useState(false);
  const noPlan = useNoPlanAccounts({ setups, isEnabled: wasNoPlanOpen });
  const tabs = setups ? sortIntoTabs(setups) : null;
  const paging = {
    search,
    limit,
    onMore: () => setLimit(limit + ROWS_AT_A_TIME),
  };

  function changeTab(value: string) {
    if (!isTabID(value)) return;
    onTabChange(value);
    setLimit(ROWS_AT_A_TIME);
    if (value === "no-plan") setWasNoPlanOpen(true);
  }

  function getCount(id: TabID) {
    return id === "no-plan" ? noPlan.count : tabs?.[id].length;
  }

  const isCounted = tabs !== null && (tab !== "no-plan" || !!noPlan.count);
  return (
    <TabsLine value={tab} onValueChange={changeTab} variant="compact">
      <div
        // Keeps customers' addresses out of what clicks and replays record.
        className="ph-no-capture flex flex-col gap-4"
      >
        <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between md:gap-6">
          <div className="-m-1 min-w-0 overflow-x-auto p-1">
            {/* The underline is measured as the tabs appear, so they appear anew
                once the open one's count is there. */}
            <TabsLineList key={isCounted ? "counted" : "loading"}>
              {TABS.map(({ id, label }) => (
                <TabsLineTrigger key={id} value={id}>
                  {[label, getCount(id)]
                    .filter((part) => part !== undefined)
                    .join(" ")}
                </TabsLineTrigger>
              ))}
            </TabsLineList>
          </div>
          <SearchInput
            value={search}
            onChange={(value) => {
              setSearch(value);
              setLimit(ROWS_AT_A_TIME);
            }}
            placeholder="Find a company"
            autoComplete="off"
            spellCheck={false}
            size="small"
            className="md:w-64"
          />
        </div>
        <TabsLineContent value={tab} className="mt-0">
          <div className="overflow-hidden rounded-2xl border border-border-base bg-surface">
            {tab === "no-plan" ? (
              <NoPlanRows
                {...paging}
                noPlan={noPlan}
                onSetUp={onSetUp}
                onTurnOn={onTurnOn}
                onTurnOff={onTurnOff}
              />
            ) : (
              <SetupRows
                {...paging}
                tab={tab}
                setups={tabs ? putFirst(tabs[tab], newSetupID) : undefined}
                isError={isError}
                onRetry={onRetry}
                newSetupID={newSetupID}
                onOpen={onOpen}
                onFix={onFix}
                onSetUp={() => onSetUp()}
              />
            )}
          </div>
        </TabsLineContent>
      </div>
    </TabsLine>
  );
}
