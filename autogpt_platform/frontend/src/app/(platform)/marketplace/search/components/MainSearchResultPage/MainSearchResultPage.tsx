import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { GetV2ListStoreAgentsParams } from "@/app/api/__generated__/models/getV2ListStoreAgentsParams";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import { AgentsSection } from "../../../components/AgentsSection/AgentsSection";
import { ExpertCard } from "../../../components/ExpertsSection/components/ExpertCard";
import { FeaturedCreators } from "../../../components/FeaturedCreators/FeaturedCreators";
import { MainSearchResultPageLoading } from "../../../components/MainSearchResultPageLoading";
import { SearchBar } from "../../../components/SearchBar/SearchBar";
import { SectionHeader } from "../../../components/SectionHeader";
import { SkillCard } from "../../../components/SkillsSection/components/SkillCard";
import { SearchFilterChips } from "./components/SearchFilterChips/SearchFilterChips";
import { SortDropdown } from "./components/SortDropdown/SortDropdown";
import { useMainSearchResultPage } from "./useMainSearchResultPage";

type MarketplaceSearchSort = GetV2ListStoreAgentsParams["sorted_by"];

export const MainSearchResultPage = ({
  searchTerm,
  sort,
}: {
  searchTerm: string;
  sort: MarketplaceSearchSort;
}) => {
  const {
    agents,
    creators,
    skills,
    experts,
    hiredTemplateIds,
    totalCount,
    agentsCount,
    creatorsCount,
    skillsCount,
    expertsCount,
    handleFilterChange,
    handleSortChange,
    showAgents,
    showCreators,
    showSkills,
    showExperts,
    isExpertsVisible,
    isAgentsLoading,
    isCreatorsLoading,
    isExpertsLoading,
    isAgentsError,
    isCreatorsError,
  } = useMainSearchResultPage({ searchTerm, sort });

  // Experts gate the skeleton too: without it a roster still in flight reads
  // as zero results, and a search matching only an expert says "No results
  // found" before the card arrives.
  const isLoading = isAgentsLoading || isCreatorsLoading || isExpertsLoading;
  const hasError = isAgentsError || isCreatorsError;

  if (isLoading) {
    return <MainSearchResultPageLoading />;
  }

  if (hasError) {
    return (
      <div className="flex min-h-[500px] items-center justify-center">
        <ErrorCard
          isSuccess={false}
          responseError={{ message: "Failed to load marketplace data" }}
          context="marketplace page"
          onRetry={() => window.location.reload()}
        />
      </div>
    );
  }
  return (
    <div className="w-full">
      <div className="mx-auto min-h-screen w-full max-w-[1440px] px-6 md:px-10">
        <div className="mt-5 mb-4">
          <Button
            variant="secondary"
            size="small"
            as="NextLink"
            href="/marketplace"
            leftIcon={<Icon icon={ArrowLeft02Icon} size={16} />}
          >
            Go back
          </Button>
        </div>
        <div className="flex flex-col gap-4 md:flex-row md:items-center">
          <div className="flex-1">
            <Text
              variant="large"
              weight="medium"
              leading="6"
              as="h2"
              tone="emphasis"
            >
              Showing results for:
            </Text>
            <h1 className="font-poppins text-heading-md leading-8 font-semibold text-foreground-emphasis">
              &quot;{searchTerm}&quot;
            </h1>
          </div>
          <div className="flex-none">
            <SearchBar width="w-full md:w-[439px]" height="h-[2.75rem]" />
          </div>
        </div>

        {totalCount > 0 ? (
          <>
            <div className="mt-6 flex flex-col gap-3 md:mt-[36px] md:flex-row md:items-center md:justify-between">
              <SearchFilterChips
                totalCount={totalCount}
                agentsCount={agentsCount}
                creatorsCount={creatorsCount}
                skillsCount={skillsCount}
                expertsCount={isExpertsVisible ? expertsCount : undefined}
                onFilterChange={handleFilterChange}
              />
              <div className="mt-4 md:!mt-0">
                <SortDropdown onSort={handleSortChange} />
              </div>
            </div>
            {/* Content section */}
            <div className="min-h-[500px] max-w-[1440px] space-y-8 py-8">
              {/* Above the first list with a button that is off. */}
              {(showExperts && expertsCount > 0) ||
              (showAgents && agentsCount > 0) ? (
                <PlanLine />
              ) : null}
              {showExperts && expertsCount > 0 ? (
                <section aria-labelledby="search-experts-heading">
                  <SectionHeader
                    title="Experts"
                    titleId="search-experts-heading"
                  />
                  <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
                    {experts.map((expert) => (
                      <ExpertCard
                        key={expert.id}
                        expert={expert}
                        isHired={hiredTemplateIds.has(expert.id)}
                      />
                    ))}
                  </div>
                </section>
              ) : null}
              {showAgents && agentsCount > 0 && agents && (
                <AgentsSection agents={agents} />
              )}
              {showSkills && skillsCount > 0 ? (
                <section aria-labelledby="search-skills-heading">
                  <SectionHeader
                    title="Skills"
                    titleId="search-skills-heading"
                  />
                  <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                    {skills.map((skill) => (
                      <SkillCard
                        key={skill.slug}
                        skill={skill}
                        isInstalled={false}
                      />
                    ))}
                  </div>
                </section>
              ) : null}
              <div className="h-[1rem] w-full" />
              {showCreators && creatorsCount > 0 && creators && (
                <FeaturedCreators featuredCreators={creators} />
              )}
            </div>
          </>
        ) : (
          <div className="flex min-h-[60vh] flex-col items-center justify-center">
            <Text
              variant="lead"
              weight="medium"
              as="h3"
              tone="secondary"
              className="mb-2"
            >
              No results found
            </Text>
            <p className="text-foreground-tertiary">
              Try adjusting your search terms or filters
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
