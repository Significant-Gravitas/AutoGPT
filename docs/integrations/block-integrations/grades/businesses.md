---
description: Blocks for finding the businesses (locations) a Grades.com account manages.
layout:
  description:
    visible: false
---

# Grades Businesses
<!-- MANUAL: file_description -->
Blocks for finding the businesses (locations) a Grades.com account manages. Grades.com collects a business's reviews from Google and other review sites into one place. Each block runs on your own Grades.com API key: in your Grades.com dashboard, open https://my.grades.com/connect and create a key, then add it in AutoGPT when a Grades.com block asks for credentials.
<!-- END MANUAL -->

## Grades List Businesses

### What it is
List the businesses (locations) your API key can reach. Every other Grades.com block needs a business ID from this list.

### How it works
<!-- MANUAL: how_it_works -->
Calls `GET https://app.grades.com/api/v1/companies` with the key and outputs each business with its ID, name, location nickname, city and website. The ID is what the other Grades.com blocks take as `business_id`. The block only reads; it changes nothing.
<!-- END MANUAL -->

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| businesses | The businesses (locations) the API key can reach | List[GradesBusiness] |
| business | One business, output once for each business | GradesBusiness |
| count | How many businesses there are | int |

### Possible use case
<!-- MANUAL: use_case -->
Start a workflow that covers every location of a business: list the businesses, then loop over `business` to search each location's new reviews or build a weekly summary per location.
<!-- END MANUAL -->

---
