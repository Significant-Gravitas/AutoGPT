"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Search01Icon } from "@hugeicons/core-free-icons";
import type { ChangeEvent } from "react";

interface Props {
  searchTerm: string;
  setSearchTerm: (value: string) => void;
}

export function ArtifactsSearchBar({ searchTerm, setSearchTerm }: Props) {
  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    setSearchTerm(event.target.value);
  }

  return (
    <div
      data-testid="artifacts-search-bar"
      className="relative flex w-full min-w-0 items-center text-foreground-tertiary md:w-auto"
    >
      <Icon
        icon={Search01Icon}
        width={16}
        height={16}
        className="pointer-events-none absolute top-1/2 left-4 z-sticky -translate-y-1/2"
      />
      <Input
        label="Search files"
        id="artifacts-search-bar"
        hideLabel
        type="text"
        size="small"
        value={searchTerm}
        onChange={handleChange}
        placeholder="Search"
        // oxlint-disable-next-line design-system/no-restyle -- a pill search field with a leading icon; SearchInput is rounded-xl, a shape change
        className="min-w-0 rounded-pill pl-10 md:min-w-[16rem] lg:min-w-[20rem]"
        wrapperClassName="!mb-0"
        data-testid="artifacts-search-input"
      />
    </div>
  );
}
