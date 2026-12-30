"use client";

import { Input } from "@/components/atoms/Input/Input";
import { useLibrarySearchbar } from "./useLibrarySearchbar";
import { Search01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";

interface Props {
  setSearchTerm: (value: string) => void;
}

export function LibrarySearchBar({ setSearchTerm }: Props) {
  const { handleSearchInput } = useLibrarySearchbar({ setSearchTerm });
  const { active, isInOrganization } = useOrganizationPlaces();

  return (
    <div
      data-testid="search-bar"
      className="relative z-search-bar -mb-6 flex w-full items-center md:w-auto"
    >
      <span className="contents text-foreground-emphasis">
        <Icon
          icon={Search01Icon}
          width={18}
          height={18}
          className="absolute top-[34%] left-4 z-sticky -translate-y-1/2"
        />
      </span>

      <Input
        label="Search workflows"
        id="library-search-bar"
        hideLabel
        onChange={handleSearchInput}
        // oxlint-disable-next-line design-system/no-restyle -- Input has no leading-icon slot; pl-12 clears the search icon
        className="pl-12 md:min-w-[18rem] lg:min-w-[30rem]"
        type="text"
        data-testid="library-textbox"
        placeholder={
          active && isInOrganization
            ? `Search workflows in ${active.name}`
            : "Search workflows"
        }
      />
    </div>
  );
}
