---
description: A list of every AutoGPT block, grouped by what it does, with a one-line summary of each and a link to its inputs, outputs and use cases.
layout:
  width: default
  title:
    visible: true
  description:
    visible: false
  tableOfContents:
    visible: false
  outline:
    visible: true
  pagination:
    visible: true
  metadata:
    visible: true
---

# AutoGPT Blocks Overview

AutoGPT uses a modular approach with various "blocks" to handle different tasks. These blocks are the building blocks of AutoGPT workflows, allowing users to create complex automations by combining simple, specialized components.

{% hint style="info" %}
**Creating Your Own Blocks**

Want to create your own custom blocks? Check out our guides:

* [Build your own Blocks](https://agpt.co/docs/platform/new-blocks) - Step-by-step tutorial with examples
* [Block SDK Guide](https://agpt.co/docs/platform/block-sdk-guide) - Advanced SDK patterns with OAuth, webhooks, and provider configuration
{% endhint %}

Below is a comprehensive list of all available blocks, categorized by their primary function. Click on any block name to view its detailed documentation.

## Basic Operations

| Block Name | Description |
|------------|-------------|
| [Add Memory](block-integrations/basic.md#add-memory) | Add new memories to Mem0 with user segmentation |
| [Add To Dictionary](block-integrations/basic.md#add-to-dictionary) | Adds a new key-value pair to a dictionary |
| [Add To Library From Store](block-integrations/system/library_operations.md#add-to-library-from-store) | Add an agent from the store to your personal library |
| [Add To List](block-integrations/basic.md#add-to-list) | Adds a new entry to a list |
| [Agent Date Input](block-integrations/basic.md#agent-date-input) | Block for date input |
| [Agent Dropdown Input](block-integrations/basic.md#agent-dropdown-input) | Block for dropdown text selection |
| [Agent File Input](block-integrations/basic.md#agent-file-input) | Block for file upload input (string path for example) |
| [Agent Google Drive File Input](block-integrations/basic.md#agent-google-drive-file-input) | Agent-level input for a Google Drive file |
| [Agent Input](block-integrations/basic.md#agent-input) | A block that accepts and processes user input values within a workflow, supporting various input types and validation |
| [Agent Long Text Input](block-integrations/basic.md#agent-long-text-input) | Block for long text input (multi-line) |
| [Agent Number Input](block-integrations/basic.md#agent-number-input) | Block for number input |
| [Agent Output](block-integrations/basic.md#agent-output) | A block that records and formats workflow results for display to users, with optional Jinja2 template formatting support |
| [Agent Short Text Input](block-integrations/basic.md#agent-short-text-input) | Block for short text input (single-line) |
| [Agent Table Input](block-integrations/basic.md#agent-table-input) | Block for table data input with customizable headers |
| [Agent Time Input](block-integrations/basic.md#agent-time-input) | Block for time input |
| [Agent Toggle Input](block-integrations/basic.md#agent-toggle-input) | Block for boolean toggle input |
| [Block Installation](block-integrations/basic.md#block-installation) | Given a code string, this block allows the verification and installation of a block code into the system |
| [Concatenate Lists](block-integrations/basic.md#concatenate-lists) | Concatenates multiple lists into a single list |
| [Dictionary Is Empty](block-integrations/basic.md#dictionary-is-empty) | Checks if a dictionary is empty |
| [File Store](block-integrations/basic.md#file-store) | Downloads and stores a file from a URL, data URI, or local path |
| [Find In Dictionary](block-integrations/basic.md#find-in-dictionary) | A block that looks up a value in a dictionary, list, or object by key or index and returns the corresponding value |
| [Find In List](block-integrations/basic.md#find-in-list) | Finds the index of the value in the list |
| [Flatten List](block-integrations/basic.md#flatten-list) | Flattens a nested list structure into a single flat list |
| [Get All Memories](block-integrations/basic.md#get-all-memories) | Retrieve all memories from Mem0 with optional conversation filtering |
| [Get Latest Memory](block-integrations/basic.md#get-latest-memory) | Retrieve the latest memory from Mem0 with optional key filtering |
| [Get List Item](block-integrations/basic.md#get-list-item) | Returns the element at the given index |
| [Get Store Agent Details](block-integrations/system/store_operations.md#get-store-agent-details) | Get detailed information about an agent from the store |
| [Get Weather Information](block-integrations/basic.md#get-weather-information) | Retrieves weather information for a specified location using OpenWeatherMap API |
| [Human In The Loop](block-integrations/basic.md#human-in-the-loop) | Pause execution for human review |
| [Interleave Lists](block-integrations/basic.md#interleave-lists) | Interleaves elements from multiple lists in round-robin fashion, alternating between sources |
| [List Difference](block-integrations/basic.md#list-difference) | Computes the difference between two lists |
| [List Intersection](block-integrations/basic.md#list-intersection) | Computes the intersection of two lists, returning only elements present in both |
| [List Is Empty](block-integrations/basic.md#list-is-empty) | Checks if a list is empty |
| [List Library Agents](block-integrations/system/library_operations.md#list-library-agents) | List all agents in your personal library |
| [Note](block-integrations/basic.md#note) | A visual annotation block that displays a sticky note in the workflow editor for documentation and organization purposes |
| [Print To Console](block-integrations/basic.md#print-to-console) | A debugging block that outputs text to the console for monitoring and troubleshooting workflow execution |
| [Remove From Dictionary](block-integrations/basic.md#remove-from-dictionary) | Removes a key-value pair from a dictionary |
| [Remove From List](block-integrations/basic.md#remove-from-list) | Removes an item from a list by value or index |
| [Replace Dictionary Value](block-integrations/basic.md#replace-dictionary-value) | Replaces the value for a specified key in a dictionary |
| [Replace List Item](block-integrations/basic.md#replace-list-item) | Replaces an item at the specified index |
| [Reverse List Order](block-integrations/basic.md#reverse-list-order) | Reverses the order of elements in a list |
| [Search Memory](block-integrations/basic.md#search-memory) | Search memories in Mem0 by user |
| [Search Store Agents](block-integrations/system/store_operations.md#search-store-agents) | Search for agents in the store |
| [Slant3D Cancel Order](block-integrations/slant3d/order_status.md#slant3d-cancel-order) | Cancel an order before production starts |
| [Slant3D Create Order](block-integrations/slant3d/order.md#slant3d-create-order) | Order physical 3D-printed parts from Slant3D for manufacturing and delivery |
| [Slant3D Estimate Order](block-integrations/slant3d/order.md#slant3d-estimate-order) | Quote a 3D-printed parts order including shipping by creating an uncharged Slant3D draft |
| [Slant3D Estimate Shipping](block-integrations/slant3d/order.md#slant3d-estimate-shipping) | Estimate delivery costs for physical 3D-printed parts by creating an uncharged Slant3D order draft |
| [Slant3D Filament](block-integrations/slant3d/filament.md#slant3d-filament) | Find available materials and colors for quoting or ordering physical 3D-printed parts from Slant3D |
| [Slant3D Get Orders](block-integrations/slant3d/order_status.md#slant3d-get-orders) | Get all orders for the account |
| [Slant3D Process Order](block-integrations/slant3d/order_status.md#slant3d-process-order) | Submit an approved Slant3D draft to order physical 3D-printed parts for manufacturing and delivery |
| [Slant3D Slicer](block-integrations/slant3d/slicing.md#slant3d-slicer) | Get a live 3D printing quote for physical parts from STL URLs or attached workspace files |
| [Slant3D Tracking](block-integrations/slant3d/order_status.md#slant3d-tracking) | Track order status and shipping |
| [Store Value](block-integrations/basic.md#store-value) | Holds or receives a value and outputs it statically so that it can be used multiple times within the same agent run |
| [Universal Type Converter](block-integrations/basic.md#universal-type-converter) | This block is used to convert a value to a universal type |
| [XML Parser](block-integrations/basic.md#xml-parser) | Parses XML using gravitasml to tokenize and coverts it to dict |
| [Zip Lists](block-integrations/basic.md#zip-lists) | Zips multiple lists together into a list of grouped elements |

## Data Processing

| Block Name | Description |
|------------|-------------|
| [Airtable Create Base](block-integrations/airtable/bases.md#airtable-create-base) | Create or find a base in Airtable |
| [Airtable Create Field](block-integrations/airtable/schema.md#airtable-create-field) | Add a new field to an Airtable table |
| [Airtable Create Records](block-integrations/airtable/records.md#airtable-create-records) | Create records in an Airtable table |
| [Airtable Create Table](block-integrations/airtable/schema.md#airtable-create-table) | Create a new table in an Airtable base |
| [Airtable Delete Records](block-integrations/airtable/records.md#airtable-delete-records) | Delete records from an Airtable table |
| [Airtable Get Record](block-integrations/airtable/records.md#airtable-get-record) | Get a single record from Airtable |
| [Airtable List Bases](block-integrations/airtable/bases.md#airtable-list-bases) | List all bases in Airtable |
| [Airtable List Records](block-integrations/airtable/records.md#airtable-list-records) | List records from an Airtable table |
| [Airtable List Schema](block-integrations/airtable/schema.md#airtable-list-schema) | Get the complete schema of an Airtable base |
| [Airtable Update Field](block-integrations/airtable/schema.md#airtable-update-field) | Update field properties in an Airtable table |
| [Airtable Update Records](block-integrations/airtable/records.md#airtable-update-records) | Update records in an Airtable table |
| [Airtable Update Table](block-integrations/airtable/schema.md#airtable-update-table) | Update table properties |
| [Airtable Webhook Trigger](block-integrations/airtable/triggers.md#airtable-webhook-trigger) | Starts a flow whenever Airtable emits a webhook event |
| [Baas Bot Delete Recording](block-integrations/baas/bots.md#baas-bot-delete-recording) | Permanently delete a meeting's recorded data |
| [Baas Bot Fetch Meeting Data](block-integrations/baas/bots.md#baas-bot-fetch-meeting-data) | Retrieve recorded meeting data |
| [CallRail Call Summary](block-integrations/callrail/call_summary.md#callrail-call-summary) | Count a period's calls by marketing source, campaign, keyword or another group: answered, missed, first-time callers, average length and good leads |
| [CallRail Find Calls](block-integrations/callrail/calls.md#callrail-find-calls) | Find the calls a business got or made in a period, by company, tracker, marketing source or whether anyone answered |
| [CallRail Find Companies](block-integrations/callrail/companies.md#callrail-find-companies) | Find the companies in a CallRail account |
| [CallRail Find Form Submissions](block-integrations/callrail/forms.md#callrail-find-form-submissions) | Find the website forms people sent in a period, with their answers, marketing source, lead status and value |
| [CallRail Find Trackers](block-integrations/callrail/companies.md#callrail-find-trackers) | Find a CallRail account's trackers: the phone numbers shown in each ad, listing or website, and the phone they ring |
| [CallRail Get Call](block-integrations/callrail/calls.md#callrail-get-call) | Get one CallRail call: who called, what marketing brought them, how it was scored, and optionally its transcript and a link to the recording |
| [Clover Find Items](block-integrations/clover/items.md#clover-find-items) | Find the items a Clover business sells, with price and how many are in stock, or only those running low |
| [Clover Find Orders](block-integrations/clover/orders.md#clover-find-orders) | Find a Clover business's orders for a day or a range of days, with line items, payments, tips, refunds and totals |
| [Clover Get Business](block-integrations/clover/business.md#clover-get-business) | Get the connected Clover business's name, time zone and currency, e |
| [Clover Sales Summary](block-integrations/clover/sales.md#clover-sales-summary) | Add up a Clover business's sales for a day or a range of days: payments taken, tax, tips, refunds and net, in its own time zone and currency |
| [Clover Set Item Stock](block-integrations/clover/items.md#clover-set-item-stock) | Set how many of a Clover item are in stock, replacing the count it had |
| [Create Dictionary](block-integrations/data.md#create-dictionary) | Creates a dictionary with the specified key-value pairs |
| [Create List](block-integrations/data.md#create-list) | Creates a list with the specified values |
| [Data For Seo Keyword Suggestions](block-integrations/dataforseo/keyword_suggestions.md#data-for-seo-keyword-suggestions) | Get keyword suggestions from DataForSEO Labs Google API |
| [Data For Seo Related Keywords](block-integrations/dataforseo/related_keywords.md#data-for-seo-related-keywords) | Get related keywords from DataForSEO Labs Google API |
| [Exa Create Import](block-integrations/exa/websets_import_export.md#exa-create-import) | Import CSV data to use with websets for targeted searches |
| [Exa Delete Import](block-integrations/exa/websets_import_export.md#exa-delete-import) | Delete an import |
| [Exa Export Webset](block-integrations/exa/websets_import_export.md#exa-export-webset) | Export webset data in JSON, CSV, or JSON Lines format |
| [Exa Get Import](block-integrations/exa/websets_import_export.md#exa-get-import) | Get the status and details of an import |
| [Exa Get New Items](block-integrations/exa/websets_items.md#exa-get-new-items) | Get items added since a cursor - enables incremental processing without reprocessing |
| [Exa List Imports](block-integrations/exa/websets_import_export.md#exa-list-imports) | List all imports with pagination support |
| [Exa Update Import](block-integrations/exa/websets_import_update.md#exa-update-import) | Update the title or metadata of an Exa Websets import |
| [File Read](block-integrations/data.md#file-read) | Reads a file and returns its content as a string, with optional chunking by delimiter and size limits |
| [Firecrawl Find Data Tools](block-integrations/firecrawl/alexandria.md#firecrawl-find-data-tools) | Finds structured-data tools in Firecrawl Alexandria, free of charge: people and company search and enrichment (work emails, job titles, firmographics via Apollo, People Data Labs, FullEnrich), jobs, finance and filings, public records, places, retail and thousands more |
| [Firecrawl Run Data Tool](block-integrations/firecrawl/alexandria.md#firecrawl-run-data-tool) | Runs a Firecrawl Alexandria data tool and returns its typed, sourced records: find people by title and company, get verified work emails, enrich a company from its domain, and thousands more |
| [Google Business Profile Get Performance](block-integrations/google/business_profile_insights.md#google-business-profile-get-performance) | Reports how people found and contacted a business on Google Search and Maps: profile views by device, calls, website clicks, direction requests, messages, bookings and food orders, day by day, with totals compared to the period before |
| [Google Business Profile Get Search Keywords](block-integrations/google/business_profile_search_keywords.md#google-business-profile-get-search-keywords) | Lists the searches people typed on Google Search and Maps before finding a business, with how many people used each, over the last few months |
| [Google Business Profile List Locations](block-integrations/google/business_profile_locations.md#google-business-profile-list-locations) | Lists the businesses your Google account manages on Google Search and Maps (Google Business Profile), with each one's address, phone, website, description, category, opening hours, holiday hours and links |
| [Google Business Profile List Reviews](block-integrations/google/business_profile_reviews.md#google-business-profile-list-reviews) | Lists the Google reviews of a business on Search and Maps: each reviewer, star rating, comment and the business's reply, plus the average rating and review count |
| [Google Calendar Read Events](block-integrations/google/calendar.md#google-calendar-read-events) | Retrieves upcoming events from a Google Calendar with filtering options |
| [Google Docs Append Markdown](block-integrations/google/docs.md#google-docs-append-markdown) | Append Markdown content to the end of a Google Doc with full formatting - ideal for LLM/AI output |
| [Google Docs Append Plain Text](block-integrations/google/docs.md#google-docs-append-plain-text) | Append plain text to the end of a Google Doc (no formatting applied) |
| [Google Docs Create](block-integrations/google/docs.md#google-docs-create) | Create a new Google Doc |
| [Google Docs Delete Content](block-integrations/google/docs.md#google-docs-delete-content) | Delete a range of content from a Google Doc |
| [Google Docs Export](block-integrations/google/docs.md#google-docs-export) | Export a Google Doc to PDF, Word, text, or other formats |
| [Google Docs Find Replace Plain Text](block-integrations/google/docs.md#google-docs-find-replace-plain-text) | Find and replace plain text in a Google Doc (no formatting applied to replacement) |
| [Google Docs Format Text](block-integrations/google/docs.md#google-docs-format-text) | Apply formatting (bold, italic, color, etc |
| [Google Docs Get Metadata](block-integrations/google/docs.md#google-docs-get-metadata) | Get metadata about a Google Doc |
| [Google Docs Get Structure](block-integrations/google/docs.md#google-docs-get-structure) | Get document structure with index positions for precise editing operations |
| [Google Docs Insert Markdown At](block-integrations/google/docs.md#google-docs-insert-markdown-at) | Insert formatted Markdown at a specific position in a Google Doc - ideal for LLM/AI output |
| [Google Docs Insert Page Break](block-integrations/google/docs.md#google-docs-insert-page-break) | Insert a page break into a Google Doc |
| [Google Docs Insert Plain Text](block-integrations/google/docs.md#google-docs-insert-plain-text) | Insert plain text at a specific position in a Google Doc (no formatting applied) |
| [Google Docs Insert Table](block-integrations/google/docs.md#google-docs-insert-table) | Insert a table into a Google Doc, optionally with content and Markdown formatting |
| [Google Docs Read](block-integrations/google/docs.md#google-docs-read) | Read text content from a Google Doc |
| [Google Docs Replace All With Markdown](block-integrations/google/docs.md#google-docs-replace-all-with-markdown) | Replace entire Google Doc content with formatted Markdown - ideal for LLM/AI output |
| [Google Docs Replace Content With Markdown](block-integrations/google/docs.md#google-docs-replace-content-with-markdown) | Find text and replace it with formatted Markdown - ideal for LLM/AI output and templates |
| [Google Docs Replace Range With Markdown](block-integrations/google/docs.md#google-docs-replace-range-with-markdown) | Replace a specific index range in a Google Doc with formatted Markdown - ideal for LLM/AI output |
| [Google Docs Set Public Access](block-integrations/google/docs.md#google-docs-set-public-access) | Make a Google Doc public or private |
| [Google Docs Share](block-integrations/google/docs.md#google-docs-share) | Share a Google Doc with specific users |
| [Google Sheets Add Column](block-integrations/google/sheets.md#google-sheets-add-column) | Add a new column with a header |
| [Google Sheets Add Dropdown](block-integrations/google/sheets.md#google-sheets-add-dropdown) | Add a dropdown list (data validation) to cells |
| [Google Sheets Add Note](block-integrations/google/sheets.md#google-sheets-add-note) | Add a note to a cell in a Google Sheet |
| [Google Sheets Append Row](block-integrations/google/sheets.md#google-sheets-append-row) | Append or Add a single row to the end of a Google Sheet |
| [Google Sheets Batch Operations](block-integrations/google/sheets.md#google-sheets-batch-operations) | This block performs multiple operations on a Google Sheets spreadsheet in a single batch request |
| [Google Sheets Clear](block-integrations/google/sheets.md#google-sheets-clear) | This block clears data from a specified range in a Google Sheets spreadsheet |
| [Google Sheets Copy To Spreadsheet](block-integrations/google/sheets.md#google-sheets-copy-to-spreadsheet) | Copy a sheet from one spreadsheet to another |
| [Google Sheets Create Named Range](block-integrations/google/sheets.md#google-sheets-create-named-range) | Create a named range to reference cells by name instead of A1 notation |
| [Google Sheets Create Spreadsheet](block-integrations/google/sheets.md#google-sheets-create-spreadsheet) | This block creates a new Google Sheets spreadsheet with specified sheets |
| [Google Sheets Delete Column](block-integrations/google/sheets.md#google-sheets-delete-column) | Delete a column by header name or column letter |
| [Google Sheets Delete Rows](block-integrations/google/sheets.md#google-sheets-delete-rows) | Delete specific rows from a Google Sheet by their row indices |
| [Google Sheets Export Csv](block-integrations/google/sheets.md#google-sheets-export-csv) | Export a Google Sheet as CSV data |
| [Google Sheets Filter Rows](block-integrations/google/sheets.md#google-sheets-filter-rows) | Filter rows in a Google Sheet based on a column condition |
| [Google Sheets Find](block-integrations/google/sheets.md#google-sheets-find) | Find text in a Google Sheets spreadsheet |
| [Google Sheets Find Replace](block-integrations/google/sheets.md#google-sheets-find-replace) | This block finds and replaces text in a Google Sheets spreadsheet |
| [Google Sheets Format](block-integrations/google/sheets.md#google-sheets-format) | Format a range in a Google Sheet (sheet optional) |
| [Google Sheets Get Column](block-integrations/google/sheets.md#google-sheets-get-column) | Extract all values from a specific column |
| [Google Sheets Get Notes](block-integrations/google/sheets.md#google-sheets-get-notes) | Get notes from cells in a Google Sheet |
| [Google Sheets Get Row](block-integrations/google/sheets.md#google-sheets-get-row) | Get a specific row by its index |
| [Google Sheets Get Row Count](block-integrations/google/sheets.md#google-sheets-get-row-count) | Get row count and dimensions of a Google Sheet |
| [Google Sheets Get Unique Values](block-integrations/google/sheets.md#google-sheets-get-unique-values) | Get unique values from a column |
| [Google Sheets Import Csv](block-integrations/google/sheets.md#google-sheets-import-csv) | Import CSV data into a Google Sheet |
| [Google Sheets Insert Row](block-integrations/google/sheets.md#google-sheets-insert-row) | Insert a single row at a specific position |
| [Google Sheets List Named Ranges](block-integrations/google/sheets.md#google-sheets-list-named-ranges) | List all named ranges in a spreadsheet |
| [Google Sheets Lookup Row](block-integrations/google/sheets.md#google-sheets-lookup-row) | Look up a row by finding a value in a specific column |
| [Google Sheets Manage Sheet](block-integrations/google/sheets.md#google-sheets-manage-sheet) | Create, delete, or copy sheets (sheet optional) |
| [Google Sheets Metadata](block-integrations/google/sheets.md#google-sheets-metadata) | This block retrieves metadata about a Google Sheets spreadsheet including sheet names and properties |
| [Google Sheets Protect Range](block-integrations/google/sheets.md#google-sheets-protect-range) | Protect a cell range or entire sheet from editing |
| [Google Sheets Read](block-integrations/google/sheets.md#google-sheets-read) | A block that reads data from a Google Sheets spreadsheet using A1 notation range selection |
| [Google Sheets Remove Duplicates](block-integrations/google/sheets.md#google-sheets-remove-duplicates) | Remove duplicate rows based on specified columns |
| [Google Sheets Set Public Access](block-integrations/google/sheets.md#google-sheets-set-public-access) | Make a Google Spreadsheet public or private |
| [Google Sheets Share Spreadsheet](block-integrations/google/sheets.md#google-sheets-share-spreadsheet) | Share a Google Spreadsheet with users or get shareable link |
| [Google Sheets Sort](block-integrations/google/sheets.md#google-sheets-sort) | Sort a Google Sheet by one or two columns |
| [Google Sheets Update Cell](block-integrations/google/sheets.md#google-sheets-update-cell) | Update a single cell in a Google Sheets spreadsheet |
| [Google Sheets Update Row](block-integrations/google/sheets.md#google-sheets-update-row) | Update a specific row by its index |
| [Google Sheets Write](block-integrations/google/sheets.md#google-sheets-write) | A block that writes data to a Google Sheets spreadsheet at a specified A1 notation range |
| [Gusto Get Company](block-integrations/gusto/payrolls.md#gusto-get-company) | Get the name and ID of the company selected when connecting Gusto |
| [Gusto List Payrolls](block-integrations/gusto/payrolls.md#gusto-list-payrolls) | List upcoming and past payrolls at the connected Gusto company: pay periods, check dates, submission deadlines and whether each was processed |
| [JSON Decoder](block-integrations/data.md#json-decoder) | Decodes a JSON string into the value or data structure, it represents, e |
| [JSON Encoder](block-integrations/data.md#json-encoder) | Encodes any value or data structure into a JSON string |
| [Keyword Suggestion Extractor](block-integrations/dataforseo/keyword_suggestions.md#keyword-suggestion-extractor) | Extract individual fields from a KeywordSuggestion object |
| [Outlook Read Events](block-integrations/outlook/read_calendar.md#outlook-read-events) | List events in your Outlook calendar over a range of days |
| [Persist Information](block-integrations/data.md#persist-information) | Persists a key-value pair for use across multiple runs of an agent |
| [Quick Books Create Invoice](block-integrations/quickbooks/invoices.md#quick-books-create-invoice) | Create a QuickBooks Online invoice for a customer from product or service lines, in the customer's currency |
| [Quick Books Find Bills](block-integrations/quickbooks/bills.md#quick-books-find-bills) | Find QuickBooks Online bills from suppliers that are unpaid, overdue or paid, for one vendor, by number or by due date |
| [Quick Books Find Invoices](block-integrations/quickbooks/invoices.md#quick-books-find-invoices) | Find QuickBooks Online invoices that are unpaid, overdue or paid, for one customer, by number or by due date |
| [Quick Books Find Items](block-integrations/quickbooks/lookups.md#quick-books-find-items) | Find QuickBooks Online products and services by name, with the id and price an invoice line needs |
| [Quick Books Find Payments](block-integrations/quickbooks/payments.md#quick-books-find-payments) | Find payments QuickBooks Online received from customers, by customer or date, with the invoices each one paid |
| [Quick Books Get Bill](block-integrations/quickbooks/bills.md#quick-books-get-bill) | Get one QuickBooks Online bill, with its lines, expense accounts and what is still owed |
| [Quick Books Get Invoice](block-integrations/quickbooks/invoices.md#quick-books-get-invoice) | Get one QuickBooks Online invoice, with its lines and what is still owed |
| [RMFG Analyze Design](block-integrations/rmfg/designs.md#rmfg-analyze-design) | Uploads a STEP file to RMFG, a manufacturer that makes and ships real sheet-metal and tube-laser parts, and returns its analyzed parts: the first step before a live quote, cart or order |
| [RMFG Create Cart](block-integrations/rmfg/carts.md#rmfg-create-cart) | Creates an RMFG cart with a website checkout link for one or more configured designs, priced live with shipping and tax once an address is set |
| [RMFG Create DFM Report](block-integrations/rmfg/dfm.md#rmfg-create-dfm-report) | Runs an RMFG manufacturability (DFM) check on a configured design |
| [RMFG Create Quote](block-integrations/rmfg/quotes.md#rmfg-create-quote) | Gets a live price from RMFG, a manufacturer that laser-cuts, bends and ships real sheet-metal and tube parts, plus manufacturability findings |
| [RMFG Create Review Link](block-integrations/rmfg/review_links.md#rmfg-create-review-link) | Creates an RMFG review link so a person can inspect and adjust a design |
| [RMFG Get Cart](block-integrations/rmfg/carts.md#rmfg-get-cart) | Fetches an RMFG cart and its latest quote by ID |
| [RMFG Get DFM Report](block-integrations/rmfg/dfm.md#rmfg-get-dfm-report) | Fetches an RMFG DFM report by ID |
| [RMFG Get Design](block-integrations/rmfg/designs.md#rmfg-get-design) | Fetches an RMFG design and its analyzed parts by ID |
| [RMFG Get Order](block-integrations/rmfg/orders.md#rmfg-get-order) | Fetches an RMFG order's status and shipment tracking |
| [RMFG Get Quote](block-integrations/rmfg/quotes.md#rmfg-get-quote) | Fetches an RMFG quote by ID |
| [RMFG Get Review Link](block-integrations/rmfg/review_links.md#rmfg-get-review-link) | Fetches an RMFG review link and the configuration a person saved on it |
| [RMFG List Finishes](block-integrations/rmfg/catalog.md#rmfg-list-finishes) | Lists the finishes RMFG can apply to sheet or tube parts |
| [RMFG List Hardware](block-integrations/rmfg/catalog.md#rmfg-list-hardware) | Lists the taps, studs, nuts or standoffs RMFG can install |
| [RMFG List Materials](block-integrations/rmfg/catalog.md#rmfg-list-materials) | Lists the sheet-metal stock RMFG can cut and bend, with thickness in mm and inches |
| [RMFG List Orders](block-integrations/rmfg/orders.md#rmfg-list-orders) | Lists the RMFG account's manufacturing orders |
| [RMFG List Powder Coat Colors](block-integrations/rmfg/catalog.md#rmfg-list-powder-coat-colors) | Lists the powder-coat colors RMFG offers |
| [RMFG List Tube Profiles](block-integrations/rmfg/catalog.md#rmfg-list-tube-profiles) | Lists the tube stock profiles RMFG can laser-cut |
| [RMFG Pay Cart](block-integrations/rmfg/pay_cart.md#rmfg-pay-cart) | Pays an RMFG cart with the saved card and places a real production order |
| [RMFG Update Cart](block-integrations/rmfg/carts.md#rmfg-update-cart) | Updates an open RMFG cart's address, shipping option or items |
| [Read Spreadsheet](block-integrations/data.md#read-spreadsheet) | Reads CSV and Excel files and outputs the data as a list of dictionaries and individual rows |
| [Related Keyword Extractor](block-integrations/dataforseo/related_keywords.md#related-keyword-extractor) | Extract individual fields from a RelatedKeyword object |
| [Retrieve Information](block-integrations/data.md#retrieve-information) | Reads back a key-value pair previously saved by PersistInformationBlock |
| [SQL Query](block-integrations/data.md#sql-query) | Execute a SQL query |
| [Screenshot Web Page](block-integrations/data.md#screenshot-web-page) | Takes a screenshot of a specified website using ScreenshotOne API |
| [ShipStation Buy Label](block-integrations/shipstation/buy_label.md#shipstation-buy-label) | Buy the shipping label for a shipment in ShipStation |
| [ShipStation Compare Rates](block-integrations/shipstation/rates.md#shipstation-compare-rates) | Compare what carriers charge for a shipment in ShipStation, by its saved address, weight and size |
| [ShipStation Estimate Rates](block-integrations/shipstation/rates.md#shipstation-estimate-rates) | Estimate what carriers charge to send a parcel today, from its weight, size and postal codes |
| [ShipStation List Fulfillments](block-integrations/shipstation/fulfillments.md#shipstation-list-fulfillments) | List the orders marked as shipped in ShipStation on some days, with status and tracking number |
| [ShipStation List Inventory](block-integrations/shipstation/inventory.md#shipstation-list-inventory) | List how many of each product are on hand, promised to orders and available, for products whose stock is kept in ShipStation |
| [ShipStation List Labels](block-integrations/shipstation/labels.md#shipstation-list-labels) | List the shipping labels bought in ShipStation on some days, with cost, tracking number and where the package is |
| [ShipStation List Shipments](block-integrations/shipstation/shipments.md#shipstation-list-shipments) | List the shipments (orders) that came into ShipStation on some days, with their status, items and destination |
| [ShipStation Track Package](block-integrations/shipstation/tracking.md#shipstation-track-package) | See where a package is and when it should arrive, by tracking number or label |
| [ShipStation Void Label](block-integrations/shipstation/void_label.md#shipstation-void-label) | Void a ShipStation label that won't be used |
| [Square Create Invoice](block-integrations/square/create_invoice.md#square-create-invoice) | Draft a Square invoice for a customer from saved items or your own lines |
| [Square Find Invoices](block-integrations/square/invoices.md#square-find-invoices) | Find a Square location's invoices that are drafts, unpaid, overdue or paid, for everyone or one customer, with what is still owed |
| [Square Find Items](block-integrations/square/items.md#square-find-items) | Find the products and services in a Square catalog, with the price and ID of each variation, such as a size |
| [Square Find Payments](block-integrations/square/payments.md#square-find-payments) | Find payments a Square location took, by date, status or customer, with the tip, fees and refunds of each |
| [Square Get Invoice](block-integrations/square/invoices.md#square-get-invoice) | Get one Square invoice, with what it bills for, what is still owed and the link to pay it |
| [Square List Locations](block-integrations/square/locations.md#square-list-locations) | List a Square business's locations, with the currency and time zone of each, to pick the one other Square blocks should use |
| [Square Sales Summary](block-integrations/square/sales.md#square-sales-summary) | Add up a Square location's sales for a day or a range of days: gross, tips, refunds, fees, net and number of payments, in the location's own time zone and currency |
| [Stripe Link Create Card Spend Request](block-integrations/stripe_link/spend_request.md#stripe-link-create-card-spend-request) | Create a Stripe Link spend request for a one-time virtual card |
| [Stripe Link Create Token Spend Request](block-integrations/stripe_link/spend_request.md#stripe-link-create-token-spend-request) | MPP step 2 of 3: ask the user to authorize a payment to a merchant that answers HTTP 402, and provision a Shared Payment Token for it |
| [Stripe Link Get Payment Challenge](block-integrations/stripe_link/mpp.md#stripe-link-get-payment-challenge) | MPP step 1 of 3: read a merchant's HTTP 402 payment challenge to learn its network ID and amount |
| [Stripe Link Get Shipping Address](block-integrations/stripe_link/profile.md#stripe-link-get-shipping-address) | Get the delivery addresses saved on the user's Link wallet, with the default one resolved for you |
| [Stripe Link Get Spend Request Status](block-integrations/stripe_link/spend_request.md#stripe-link-get-spend-request-status) | Check whether a Stripe Link spend request has been approved yet |
| [Stripe Link Get User Info](block-integrations/stripe_link/profile.md#stripe-link-get-user-info) | Get the Link account holder's name, email and phone |
| [Stripe Link List Payment Methods](block-integrations/stripe_link/spend_request.md#stripe-link-list-payment-methods) | List the cards and bank accounts in the user's Link wallet |
| [Stripe Link MPP Pay](block-integrations/stripe_link/mpp.md#stripe-link-mpp-pay) | MPP step 3 of 3: spend an approved Shared Payment Token at the merchant's endpoint |
| [Stripe Link Retrieve Card](block-integrations/stripe_link/spend_request.md#stripe-link-retrieve-card) | Get the one-time virtual card number and CVC for an approved spend request, to type into a normal checkout form |
| [Stripe Subscription Trigger](block-integrations/stripe/triggers.md#stripe-subscription-trigger) | Triggers on Stripe subscription events (new, upgrade, cancel) |
| [Treg Extract Structured Data](block-integrations/treg/pages.md#treg-extract-structured-data) | Pull typed data out of a web page, described by a JSON schema or a plain-English instruction, through Treg |
| [Xero Create Invoice](block-integrations/xero/invoices.md#xero-create-invoice) | Create a Xero sales invoice for a customer, in the customer's currency, as a draft or approved |
| [Xero Find Accounts](block-integrations/xero/lookups.md#xero-find-accounts) | Find accounts in a Xero organisation's chart of accounts, with the code an invoice line is booked to and its default tax rate |
| [Xero Find Bills](block-integrations/xero/bills.md#xero-find-bills) | Find Xero bills from suppliers that are unpaid, overdue, paid or still drafts, for one supplier, by number or by due date |
| [Xero Find Invoices](block-integrations/xero/invoices.md#xero-find-invoices) | Find Xero sales invoices that are unpaid, overdue, paid or still drafts, for one customer, by number or by due date |
| [Xero Find Items](block-integrations/xero/lookups.md#xero-find-items) | Find Xero products and services by name or code, with the code, price and account an invoice line needs |
| [Xero Find Payments](block-integrations/xero/payments.md#xero-find-payments) | Find payments a Xero organisation received from customers against invoices or paid to suppliers against bills, by contact or date, with the invoice or bill each one paid |
| [Xero Find Tax Rates](block-integrations/xero/lookups.md#xero-find-tax-rates) | Find a Xero organisation's tax rates, with the tax type an invoice line names and the rate in percent |
| [Xero Get Bill](block-integrations/xero/bills.md#xero-get-bill) | Get one Xero bill, with its lines, expense accounts and what is still owed |
| [Xero Get Invoice](block-integrations/xero/invoices.md#xero-get-invoice) | Get one Xero sales invoice, with its lines, tax and what is still owed |

## Text Processing

| Block Name | Description |
|------------|-------------|
| [Code Extraction](block-integrations/text.md#code-extraction) | Extracts code blocks from text and identifies their programming languages |
| [Combine Texts](block-integrations/text.md#combine-texts) | This block combines multiple input texts into a single output text |
| [Countdown Timer](block-integrations/text.md#countdown-timer) | This block triggers after a specified duration |
| [Extract Text Information](block-integrations/text.md#extract-text-information) | This block extracts the text from the given text using the pattern (regex) |
| [Fill Text Template](block-integrations/text.md#fill-text-template) | This block formats the given texts using the format template |
| [Get Current Date](block-integrations/text.md#get-current-date) | This block outputs the current date, as it is now, with an optional offset |
| [Get Current Date And Time](block-integrations/text.md#get-current-date-and-time) | This block outputs the current date and time |
| [Get Current Time](block-integrations/text.md#get-current-time) | This block outputs the current time |
| [Match Text Pattern](block-integrations/text.md#match-text-pattern) | Matches text against a regex pattern and forwards data to positive or negative output based on the match |
| [Text Decoder](block-integrations/text.md#text-decoder) | Decodes a string containing escape sequences into actual text |
| [Text Encoder](block-integrations/text.md#text-encoder) | Encodes a string by converting special characters into escape sequences |
| [Text Replace](block-integrations/text.md#text-replace) | This block is used to replace a text with a new text |
| [Text Split](block-integrations/text.md#text-split) | This block is used to split a text into a list of strings |
| [Word Character Count](block-integrations/text.md#word-character-count) | Counts the number of words and characters in a given text |

## AI and Language Models

| Block Name | Description |
|------------|-------------|
| [AI Ad Maker Video Creator](block-integrations/llm.md#ai-ad-maker-video-creator) | Creates an AI‑generated 30‑second advert (text + images) |
| [AI Condition](block-integrations/llm.md#ai-condition) | Uses AI to evaluate natural language conditions and provide conditional outputs |
| [AI Conversation](block-integrations/llm.md#ai-conversation) | A block that facilitates multi-turn conversations with a Large Language Model (LLM), maintaining context across message exchanges |
| [AI Image Customizer](block-integrations/llm.md#ai-image-customizer) | Generate and edit custom images using Google's Nano-Banana models from Gemini |
| [AI Image Editor](block-integrations/llm.md#ai-image-editor) | Edit images using Flux Kontext or Google Nano Banana models |
| [AI Image Generator](block-integrations/llm.md#ai-image-generator) | Generate images using various AI models through a unified interface |
| [AI List Generator](block-integrations/llm.md#ai-list-generator) | A block that creates lists of items based on prompts using a Large Language Model (LLM), with optional source data for context |
| [AI Music Generator](block-integrations/llm.md#ai-music-generator) | This block makes a music track from a description, with Google's Lyria or Stability AI's Stable Audio on Replicate |
| [AI Screenshot To Video Ad](block-integrations/llm.md#ai-screenshot-to-video-ad) | Turns a screenshot into an engaging, avatar‑narrated video advert |
| [AI Shortform Video Creator](block-integrations/llm.md#ai-shortform-video-creator) | Creates a shortform video using revid |
| [AI Structured Response Generator](block-integrations/llm.md#ai-structured-response-generator) | A block that generates structured JSON responses using a Large Language Model (LLM), with schema validation and format enforcement |
| [AI Text Generator](block-integrations/llm.md#ai-text-generator) | A block that produces text responses using a Large Language Model (LLM) based on customizable prompts and system instructions |
| [AI Text Summarizer](block-integrations/llm.md#ai-text-summarizer) | A block that summarizes long texts using a Large Language Model (LLM), with configurable focus topics and summary styles |
| [AI Video Generator](block-integrations/fal/ai_video_generator.md#ai-video-generator) | Generate videos using FAL AI models |
| [Ask Google Developer Docs](block-integrations/google/developer_docs.md#ask-google-developer-docs) | Answer a question about Google developer products with an answer Google writes from its official documentation, plus the passages it used |
| [Bannerbear Text Overlay](block-integrations/bannerbear/text_overlay.md#bannerbear-text-overlay) | Add text overlay to images using Bannerbear templates |
| [Claude Code](block-integrations/llm.md#claude-code) | Execute tasks using Claude Code in an E2B sandbox |
| [Code Generation](block-integrations/llm.md#code-generation) | Generate or refactor code using an OpenAI API key or a connected ChatGPT plan through Codex App Server |
| [Create HeyGen Avatar Video](block-integrations/heygen/avatar_video.md#create-heygen-avatar-video) | Creates a video of a HeyGen avatar speaking your script |
| [Create Talking Avatar Video](block-integrations/llm.md#create-talking-avatar-video) | This block integrates with D-ID to create video clips and retrieve their URLs |
| [Exa Agent Run](block-integrations/exa/agent.md#exa-agent-run) | Run Exa Agent, Exa's research agent, for deep research, list building and enrichment |
| [Exa Answer](block-integrations/exa/answers.md#exa-answer) | Get an LLM answer to a question informed by Exa search results, with citations; optionally as structured JSON |
| [Exa Create Enrichment](block-integrations/exa/websets_enrichment.md#exa-create-enrichment) | Create enrichments to extract additional structured data from webset items |
| [Exa Create Research](block-integrations/exa/research.md#exa-create-research) | Create a research task with optional waiting |
| [Get Google Maps Platform Coding Instructions](block-integrations/google/maps_platform_docs.md#get-google-maps-platform-coding-instructions) | Get Google's system prompt for AI assistants that write Google Maps Platform code |
| [Ideogram Model](block-integrations/llm.md#ideogram-model) | This block runs Ideogram models with both simple and advanced settings |
| [Jev Ask Many](block-integrations/typesafe/ask_many.md#jev-ask-many) | Ask multiple Choice, Score, or Noul questions of one shared state with Jev in a single call |
| [Jev Choice](block-integrations/typesafe/choice.md#jev-choice) | Make a typed choice with Jev |
| [Jev Filter](block-integrations/typesafe/filter.md#jev-filter) | Filter items with sequential Jev scores, one call per item |
| [Jev Pick Best](block-integrations/typesafe/pick_best.md#jev-pick-best) | Choose the best candidate using Jev and rank candidates directly by its probabilities |
| [Jev Route](block-integrations/typesafe/route.md#jev-route) | Route data using Jev's typed choice |
| [Jev Score](block-integrations/typesafe/score.md#jev-score) | Score evidence with Jev using an explicit ordered scale |
| [Jev Yes No](block-integrations/typesafe/yes_no.md#jev-yes-no) | Ask Jev a plain-language yes/no question and forward data to the chosen pin, or unsure below your confidence threshold |
| [Jina Chunking](block-integrations/jina/chunking.md#jina-chunking) | Chunks texts using Jina AI's segmentation service |
| [Jina Embedding](block-integrations/jina/embeddings.md#jina-embedding) | Generates embeddings using Jina AI |
| [Orchestrator](block-integrations/llm.md#orchestrator) | Uses AI to intelligently decide what tool to use |
| [Perplexity](block-integrations/llm.md#perplexity) | Query Perplexity's sonar models with real-time web search capabilities and receive annotated responses with source citations |
| [Replicate Flux Advanced Model](block-integrations/replicate/flux_advanced.md#replicate-flux-advanced-model) | This block runs Flux models on Replicate with advanced settings |
| [Replicate Model](block-integrations/replicate/replicate_block.md#replicate-model) | Run Replicate models synchronously |
| [Smart Search](block-integrations/dataforb2b/reasoning.md#smart-search) | Natural-language search for people, leads or companies using DataForB2B's B2B database — describe your ideal lead or ICP in plain English and get matching profiles |
| [Stagehand Act](block-integrations/stagehand/blocks.md#stagehand-act) | Interact with a web page by performing actions on a web page |
| [Stagehand Extract](block-integrations/stagehand/blocks.md#stagehand-extract) | Extract structured data from a webpage |
| [Stagehand Observe](block-integrations/stagehand/blocks.md#stagehand-observe) | Find suggested actions for your workflows |
| [Unreal Text To Speech](block-integrations/llm.md#unreal-text-to-speech) | Converts text to speech using the Unreal Speech API |
| [Video Narration](block-integrations/video/narration.md#video-narration) | Generate AI narration and add to video |

## Search and Information Retrieval

| Block Name | Description |
|------------|-------------|
| [AnySearch](block-integrations/anysearch/search.md#anysearch) | Searches the web using AnySearch - general queries plus vertical domains (finance, academic, health, legal, and more) via domain/sub_domain filters |
| [AnySearch Domains](block-integrations/anysearch/domains.md#anysearch-domains) | Discovers the AnySearch domain and sub-domain catalog (sub-domain names and their parameter contracts) via the public GET catalog endpoints |
| [AnySearch Extract](block-integrations/anysearch/extract.md#anysearch-extract) | Extracts readable content from a single URL using AnySearch, optimized for LLM consumption |
| [AnySearch Parallel Search](block-integrations/anysearch/parallel_search.md#anysearch-parallel-search) | Runs several AnySearch queries in parallel (client-side concurrency via asyncio) |
| [Ask Wolfram](block-integrations/wolfram/llm_api.md#ask-wolfram) | Ask Wolfram Alpha a question |
| [Context Dev Scrape](block-integrations/contextdev/scrape.md#context-dev-scrape) | Reads a web page and returns it as clean Markdown |
| [Context Dev Search](block-integrations/contextdev/search.md#context-dev-search) | Searches the web and returns the title, link and summary of each result |
| [Exa Batch Search Monitors](block-integrations/exa/search_monitors_batch.md#exa-batch-search-monitors) | Delete, pause or unpause every Exa Search Monitor matching a name, status or metadata filter (previews by default) |
| [Exa Bulk Webset Items](block-integrations/exa/websets_items.md#exa-bulk-webset-items) | Get all items from a webset in bulk (with configurable limits) |
| [Exa Cancel Agent Run](block-integrations/exa/agent_manage.md#exa-cancel-agent-run) | Cancel an Exa Agent run immediately |
| [Exa Cancel Enrichment](block-integrations/exa/websets_enrichment.md#exa-cancel-enrichment) | Cancel a running enrichment operation |
| [Exa Cancel Webset](block-integrations/exa/websets.md#exa-cancel-webset) | Cancel all operations being performed on a Webset |
| [Exa Cancel Webset Search](block-integrations/exa/websets_search.md#exa-cancel-webset-search) | Cancel a running webset search |
| [Exa Contents](block-integrations/exa/contents.md#exa-contents) | Fetches clean text, highlights or summaries for known URLs with Exa Contents, using cached copies or fresh fetches |
| [Exa Create Monitor](block-integrations/exa/websets_monitor.md#exa-create-monitor) | Create automated monitors to keep websets updated with fresh data on a schedule |
| [Exa Create Or Find Webset](block-integrations/exa/websets.md#exa-create-or-find-webset) | Create a new webset or return existing one by external_id (idempotent operation) |
| [Exa Create Search Monitor](block-integrations/exa/search_monitors.md#exa-create-search-monitor) | Create an Exa Search Monitor that re-runs a search on a schedule and posts only new results to a webhook (pair it with the Exa Search Monitor Trigger block) |
| [Exa Create Webset](block-integrations/exa/websets.md#exa-create-webset) | Create a new Exa Webset for persistent web search collections with optional waiting for initial results |
| [Exa Create Webset Search](block-integrations/exa/websets_search.md#exa-create-webset-search) | Add a new search to an existing webset to find more items |
| [Exa Create Webset Webhook](block-integrations/exa/websets_webhooks.md#exa-create-webset-webhook) | Create an Exa Websets webhook that sends the chosen events to a URL, and get its one-time signing secret |
| [Exa Delete Agent Run](block-integrations/exa/agent_manage.md#exa-delete-agent-run) | Permanently delete a stored Exa Agent run and its output |
| [Exa Delete Enrichment](block-integrations/exa/websets_enrichment.md#exa-delete-enrichment) | Delete an enrichment from a webset |
| [Exa Delete Monitor](block-integrations/exa/websets_monitor.md#exa-delete-monitor) | Delete a monitor from a webset |
| [Exa Delete Search Monitor](block-integrations/exa/search_monitors_manage.md#exa-delete-search-monitor) | Permanently delete an Exa Search Monitor, stopping its runs |
| [Exa Delete Webset](block-integrations/exa/websets.md#exa-delete-webset) | Delete a Webset and all its items |
| [Exa Delete Webset Item](block-integrations/exa/websets_items.md#exa-delete-webset-item) | Delete a specific item from a webset |
| [Exa Delete Webset Webhook](block-integrations/exa/websets_webhooks.md#exa-delete-webset-webhook) | Delete an Exa Websets webhook so Exa stops delivering to it |
| [Exa Find Or Create Search](block-integrations/exa/websets_search.md#exa-find-or-create-search) | Find existing search by query or create new - prevents duplicate searches in workflows |
| [Exa Find Similar](block-integrations/exa/similar.md#exa-find-similar) | Deprecated by Exa: prefer the Exa Search block with a query describing the source page |
| [Exa Get Agent Run](block-integrations/exa/agent_lookup.md#exa-get-agent-run) | Get an Exa Agent run's status and, once it has finished, its answer, structured output, citations and cost |
| [Exa Get Enrichment](block-integrations/exa/websets_enrichment.md#exa-get-enrichment) | Get the status and details of a webset enrichment |
| [Exa Get Monitor](block-integrations/exa/websets_monitor.md#exa-get-monitor) | Get the details and status of a webset monitor |
| [Exa Get Research](block-integrations/exa/research_queries.md#exa-get-research) | Get status and results of a research task |
| [Exa Get Search Monitor](block-integrations/exa/search_monitors_manage.md#exa-get-search-monitor) | Get an Exa Search Monitor's query, schedule, webhook and status |
| [Exa Get Search Monitor Run](block-integrations/exa/search_monitor_runs.md#exa-get-search-monitor-run) | Get an Exa Search Monitor run's status, new results and synthesized findings |
| [Exa Get Webset](block-integrations/exa/websets.md#exa-get-webset) | Retrieve a Webset by ID or external ID |
| [Exa Get Webset Event](block-integrations/exa/websets_events.md#exa-get-webset-event) | Get one Exa Websets event and the resource it is about |
| [Exa Get Webset Item](block-integrations/exa/websets_items.md#exa-get-webset-item) | Get a specific item from a webset by its ID |
| [Exa Get Webset Monitor Run](block-integrations/exa/websets_monitor_runs.md#exa-get-webset-monitor-run) | Get the status and outcome of one scheduled run of a Websets monitor |
| [Exa Get Webset Search](block-integrations/exa/websets_search.md#exa-get-webset-search) | Get the status and details of a webset search |
| [Exa Get Webset Webhook](block-integrations/exa/websets_webhooks.md#exa-get-webset-webhook) | Get an Exa Websets webhook's URL, events, status and metadata |
| [Exa Get Websets Team Info](block-integrations/exa/websets_team.md#exa-get-websets-team-info) | Get your team's Websets concurrency usage and limits, to check capacity before launching large websets |
| [Exa List Agent Run Events](block-integrations/exa/agent_manage.md#exa-list-agent-run-events) | List an Exa Agent run's stored events (created, started, completed, failed, cancelled, plus progress) |
| [Exa List Agent Runs](block-integrations/exa/agent_manage.md#exa-list-agent-runs) | List your Exa Agent runs, newest first, with paging |
| [Exa List Monitors](block-integrations/exa/websets_monitor.md#exa-list-monitors) | List all monitors with optional webset filtering |
| [Exa List Research](block-integrations/exa/research.md#exa-list-research) | List research tasks with pagination support |
| [Exa List Search Monitor Runs](block-integrations/exa/search_monitor_runs.md#exa-list-search-monitor-runs) | List an Exa Search Monitor's runs, newest first, with status and output |
| [Exa List Search Monitors](block-integrations/exa/search_monitors_manage.md#exa-list-search-monitors) | List Exa Search Monitors, filtered by status, name or metadata |
| [Exa List Webset Events](block-integrations/exa/websets_events.md#exa-list-webset-events) | List Exa Websets events (new items, finished searches, monitor runs and more) from the last 60 days |
| [Exa List Webset Items](block-integrations/exa/websets_items.md#exa-list-webset-items) | List items in a webset with pagination support |
| [Exa List Webset Monitor Runs](block-integrations/exa/websets_monitor_runs.md#exa-list-webset-monitor-runs) | List the scheduled runs of a Websets monitor, to check whether its updates succeeded |
| [Exa List Webset Webhook Attempts](block-integrations/exa/websets_webhook_attempts.md#exa-list-webset-webhook-attempts) | List an Exa Websets webhook's delivery attempts, with status codes and responses, to debug failed deliveries |
| [Exa List Webset Webhooks](block-integrations/exa/websets_webhook_attempts.md#exa-list-webset-webhooks) | List your team's active Exa Websets webhooks |
| [Exa List Websets](block-integrations/exa/websets.md#exa-list-websets) | List all Websets with pagination support, optionally filtered by ID, external ID or title |
| [Exa Preview Webset](block-integrations/exa/websets.md#exa-preview-webset) | Preview how a search query will be interpreted before creating a webset |
| [Exa Search](block-integrations/exa/search.md#exa-search) | Searches the web with Exa and returns ranked pages with their text or highlights |
| [Exa Stop Agent Run](block-integrations/exa/agent_manage.md#exa-stop-agent-run) | Stop an Exa Agent run early and return the results gathered so far (stop reason 'stopped') |
| [Exa Trigger Search Monitor](block-integrations/exa/search_monitor_runs.md#exa-trigger-search-monitor) | Run an Exa Search Monitor now; results go to its webhook and can also be read with List/Get Search Monitor Runs |
| [Exa Update Enrichment](block-integrations/exa/websets_enrichment.md#exa-update-enrichment) | Update an existing enrichment configuration |
| [Exa Update Monitor](block-integrations/exa/websets_monitor.md#exa-update-monitor) | Update a monitor's status, schedule, search settings or metadata |
| [Exa Update Search Monitor](block-integrations/exa/search_monitors_update.md#exa-update-search-monitor) | Update an Exa Search Monitor: pause or resume it, or change its query, schedule, output format or webhook |
| [Exa Update Webset](block-integrations/exa/websets.md#exa-update-webset) | Update the title or metadata of an existing Webset |
| [Exa Update Webset Webhook](block-integrations/exa/websets_webhooks.md#exa-update-webset-webhook) | Update an Exa Websets webhook's URL, events or metadata |
| [Exa Wait For Agent Run](block-integrations/exa/agent_lookup.md#exa-wait-for-agent-run) | Wait for an Exa Agent run to finish, then return its answer, structured output, citations and cost |
| [Exa Wait For Enrichment](block-integrations/exa/websets_polling.md#exa-wait-for-enrichment) | Wait for a webset enrichment to complete with progress tracking |
| [Exa Wait For Research](block-integrations/exa/research_queries.md#exa-wait-for-research) | Wait for a research task to complete with configurable timeout |
| [Exa Wait For Search](block-integrations/exa/websets_polling.md#exa-wait-for-search) | Wait for a specific webset search to complete with progress tracking |
| [Exa Wait For Webset](block-integrations/exa/websets_polling.md#exa-wait-for-webset) | Wait for a webset to reach a specific status with progress tracking |
| [Exa Webset Items Summary](block-integrations/exa/websets_items.md#exa-webset-items-summary) | Get a summary of webset items without retrieving all data |
| [Exa Webset Status](block-integrations/exa/websets.md#exa-webset-status) | Get a quick status overview of a webset |
| [Exa Webset Summary](block-integrations/exa/websets.md#exa-webset-summary) | Get a comprehensive summary of a webset with samples and statistics |
| [Extract Website Content](block-integrations/jina/search.md#extract-website-content) | This block scrapes the content from the given web URL |
| [Fact Checker](block-integrations/jina/fact_checker.md#fact-checker) | This block checks the factuality of a given statement using Jina AI's Grounding API |
| [Firecrawl Crawl](block-integrations/firecrawl/crawl.md#firecrawl-crawl) | Firecrawl crawls websites to extract comprehensive data while bypassing blockers |
| [Firecrawl Extract](block-integrations/firecrawl/extract.md#firecrawl-extract) | Firecrawl crawls websites to extract comprehensive data while bypassing blockers |
| [Firecrawl Map Website](block-integrations/firecrawl/map.md#firecrawl-map-website) | Firecrawl maps a website to extract all the links |
| [Firecrawl Scrape](block-integrations/firecrawl/scrape.md#firecrawl-scrape) | Firecrawl scrapes a website to extract comprehensive data while bypassing blockers |
| [Firecrawl Search](block-integrations/firecrawl/search.md#firecrawl-search) | Firecrawl searches the web for the given query |
| [Get Person Detail](block-integrations/apollo/person.md#get-person-detail) | Get detailed person data with Apollo API, including email reveal |
| [Get Wikipedia Summary](block-integrations/search.md#get-wikipedia-summary) | This block fetches the summary of a given topic from Wikipedia |
| [Google Maps Search](block-integrations/search.md#google-maps-search) | Search Google Maps for businesses and other places that match a text query |
| [Hacker News Get Item](block-integrations/hacker_news/items.md#hacker-news-get-item) | Get a Hacker News story, comment, poll or job by its id or link, with its comments as a list in reading order |
| [Hacker News Get Stories](block-integrations/hacker_news/stories.md#hacker-news-get-stories) | Get the top (front page), new, best, Ask HN, Show HN or job stories from Hacker News, in the order Hacker News ranks them |
| [Hacker News Get User](block-integrations/hacker_news/users.md#hacker-news-get-user) | Get a Hacker News user's profile by username: karma, when the account was created, the about text and how many items they have posted |
| [Hacker News Search](block-integrations/hacker_news/search.md#hacker-news-search) | Search Hacker News stories and comments by keyword, author, date, points or linked domain, sorted by relevance or newest first |
| [Parallel Ask Many Decisions](block-integrations/parallel/ask_many.md#parallel-ask-many-decisions) | Ask several yes/no, choice and score questions about one subject in a single Parallel request, answered from shared current web evidence |
| [Parallel Score Decision](block-integrations/parallel/score.md#parallel-score-decision) | Rate something on an ordered scale you define, using current web evidence from Parallel |
| [Sam Gov Get Registration](block-integrations/sam_gov/entities.md#sam-gov-get-registration) | Check a public SAM |
| [Sam Gov Search Opportunities](block-integrations/sam_gov/opportunities.md#sam-gov-search-opportunities) | Find federal contract opportunities on SAM |
| [Search Filter Typeahead](block-integrations/dataforb2b/typeahead.md#search-filter-typeahead) | Resolve the exact filter value (company, industry, job title, skill, school, investor, location, category) for people and company searches with DataForB2B |
| [Search Organizations](block-integrations/apollo/organization.md#search-organizations) | Search for organizations in Apollo |
| [Search People](block-integrations/apollo/people.md#search-people) | Search for people in Apollo |
| [Search The Web](block-integrations/jina/search.md#search-the-web) | This block searches the internet for the given search query |
| [Tavily Crawl](block-integrations/tavily/crawl.md#tavily-crawl) | Crawls a website with Tavily, following links from the root URL and extracting page content |
| [Tavily Extract](block-integrations/tavily/extract.md#tavily-extract) | Extracts page content from one or more URLs using Tavily, optimized for LLM consumption |
| [Tavily Map](block-integrations/tavily/map.md#tavily-map) | Maps a website's structure with Tavily, discovering its URLs without extracting content |
| [Tavily Search](block-integrations/tavily/search.md#tavily-search) | Searches the web using Tavily's AI-native search API |
| [Treg Extract Web Page](block-integrations/treg/pages.md#treg-extract-web-page) | Read a web page's main content as clean text, through Treg's cheapest working page extractor |
| [Treg Get LinkedIn Company](block-integrations/treg/linkedin.md#treg-get-linkedin-company) | Read a LinkedIn company page through Treg, without a LinkedIn account or scraper |
| [Treg Get LinkedIn Profile](block-integrations/treg/linkedin.md#treg-get-linkedin-profile) | Read a LinkedIn member's public profile through Treg, without a LinkedIn account or scraper |
| [Treg Google Maps Search](block-integrations/treg/search.md#treg-google-maps-search) | Find businesses and places on Google Maps through Treg |
| [Treg Map Website](block-integrations/treg/pages.md#treg-map-website) | List the pages on a website, through Treg |
| [Treg Web Search](block-integrations/treg/search.md#treg-web-search) | Search the web, news, Google, research papers or YouTube through Treg, which picks the cheapest working search provider |
| [Validate Emails](block-integrations/zerobounce/validate_emails.md#validate-emails) | Validate emails |

## Social Media and Content

| Block Name | Description |
|------------|-------------|
| [Approve Reddit Post](block-integrations/misc.md#approve-reddit-post) | Approves a Reddit post or comment from the mod queue |
| [Ban Subreddit User](block-integrations/misc.md#ban-subreddit-user) | Bans a user from a subreddit |
| [Create Discord Thread](block-integrations/discord/bot_blocks.md#create-discord-thread) | Creates a new thread in a Discord channel |
| [Create Reddit Post](block-integrations/misc.md#create-reddit-post) | Create a new post on a subreddit |
| [Delete Reddit Comment](block-integrations/misc.md#delete-reddit-comment) | Delete a Reddit comment that you own |
| [Delete Reddit Post](block-integrations/misc.md#delete-reddit-post) | Delete a Reddit post that you own |
| [Delete Telegram Message](block-integrations/telegram/blocks.md#delete-telegram-message) | Delete a message from a Telegram chat |
| [Discord Channel Info](block-integrations/discord/bot_blocks.md#discord-channel-info) | Resolves Discord channel names to IDs and vice versa |
| [Discord Get Current User](block-integrations/discord/oauth_blocks.md#discord-get-current-user) | Gets information about the currently authenticated Discord user using OAuth2 credentials |
| [Discord User Info](block-integrations/discord/bot_blocks.md#discord-user-info) | Gets information about a Discord user by their ID |
| [Edit Reddit Post](block-integrations/misc.md#edit-reddit-post) | Edit the body text of an existing Reddit post that you own |
| [Edit Telegram Message](block-integrations/telegram/blocks.md#edit-telegram-message) | Edit the text of an existing message sent by the bot |
| [Facebook Get New Comments](block-integrations/facebook/comments.md#facebook-get-new-comments) | Get the comments people wrote on your Facebook Page's posts since the last check, with who wrote each one and on which post |
| [Facebook Hide Comment](block-integrations/facebook/comment_actions.md#facebook-hide-comment) | Hide a comment on one of your Facebook Page's posts, or show it again |
| [Facebook Reply To Comment](block-integrations/facebook/comment_actions.md#facebook-reply-to-comment) | Post a public reply, as your Facebook Page, under a comment on one of its posts |
| [Get Linkedin Profile](block-integrations/enrichlayer/linkedin.md#get-linkedin-profile) | Fetch LinkedIn profile data using Enrichlayer |
| [Get Linkedin Profile Picture](block-integrations/enrichlayer/linkedin.md#get-linkedin-profile-picture) | Get LinkedIn profile pictures using Enrichlayer |
| [Get Reddit Comment](block-integrations/misc.md#get-reddit-comment) | Get details about a specific Reddit comment by its ID |
| [Get Reddit Comment Replies](block-integrations/misc.md#get-reddit-comment-replies) | Get replies to a specific Reddit comment |
| [Get Reddit Inbox](block-integrations/misc.md#get-reddit-inbox) | Get messages, mentions, and comment replies from your Reddit inbox |
| [Get Reddit Post](block-integrations/misc.md#get-reddit-post) | Get detailed information about a specific Reddit post by its ID |
| [Get Reddit Post Comments](block-integrations/misc.md#get-reddit-post-comments) | Get top-level comments on a Reddit post |
| [Get Reddit Posts](block-integrations/misc.md#get-reddit-posts) | This block fetches Reddit posts from a defined subreddit name |
| [Get Reddit User Info](block-integrations/misc.md#get-reddit-user-info) | Get information about a Reddit user including karma, account age, and verification status |
| [Get Subreddit Flairs](block-integrations/misc.md#get-subreddit-flairs) | Get available link flair options for a subreddit |
| [Get Subreddit Info](block-integrations/misc.md#get-subreddit-info) | Get information about a subreddit including subscriber count, description, and rules |
| [Get Subreddit Rules](block-integrations/misc.md#get-subreddit-rules) | Get the rules for a subreddit to ensure compliance before posting |
| [Get Telegram File](block-integrations/telegram/blocks.md#get-telegram-file) | Download a file from Telegram using its file_id |
| [Get User Posts](block-integrations/misc.md#get-user-posts) | Fetch posts by a specific Reddit user |
| [Instagram Get Media Comments](block-integrations/instagram/comments.md#instagram-get-media-comments) | Get the comments on one of your Instagram posts or reels, with who wrote each one and when |
| [Instagram List Media](block-integrations/instagram/media.md#instagram-list-media) | List the recent posts and reels of your Instagram business or creator account, with each one's ID, caption, link, time and comment count |
| [Instagram Reply To Comment](block-integrations/instagram/comments.md#instagram-reply-to-comment) | Post a public reply under a comment on one of your Instagram posts or reels, such as 'Sent! Check your DMs' |
| [Linkedin Person Lookup](block-integrations/enrichlayer/linkedin.md#linkedin-person-lookup) | Look up LinkedIn profiles by person information using Enrichlayer |
| [Linkedin Role Lookup](block-integrations/enrichlayer/linkedin.md#linkedin-role-lookup) | Look up LinkedIn profiles by role in a company using Enrichlayer |
| [Lock Reddit Post](block-integrations/misc.md#lock-reddit-post) | Locks or unlocks a Reddit post or comment to prevent or allow replies |
| [Mod Queue](block-integrations/misc.md#mod-queue) | Fetches the mod queue for a subreddit |
| [Post Reddit Comment](block-integrations/misc.md#post-reddit-comment) | This block posts a Reddit comment on a specified Reddit post |
| [Post To Bluesky](block-integrations/ayrshare/post_to_bluesky.md#post-to-bluesky) | Post to Bluesky using Ayrshare |
| [Post To Facebook](block-integrations/ayrshare/post_to_facebook.md#post-to-facebook) | Post to Facebook using Ayrshare |
| [Post To GMB](block-integrations/ayrshare/post_to_gmb.md#post-to-gmb) | Post to Google My Business using Ayrshare |
| [Post To Instagram](block-integrations/ayrshare/post_to_instagram.md#post-to-instagram) | Post to Instagram using Ayrshare |
| [Post To LinkedIn](block-integrations/ayrshare/post_to_linkedin.md#post-to-linkedin) | Post to LinkedIn using Ayrshare |
| [Post To Pinterest](block-integrations/ayrshare/post_to_pinterest.md#post-to-pinterest) | Post to Pinterest using Ayrshare |
| [Post To Reddit](block-integrations/ayrshare/post_to_reddit.md#post-to-reddit) | Post to Reddit using Ayrshare |
| [Post To Snapchat](block-integrations/ayrshare/post_to_snapchat.md#post-to-snapchat) | Post to Snapchat using Ayrshare |
| [Post To Telegram](block-integrations/ayrshare/post_to_telegram.md#post-to-telegram) | Post to Telegram using Ayrshare |
| [Post To Threads](block-integrations/ayrshare/post_to_threads.md#post-to-threads) | Post to Threads using Ayrshare |
| [Post To TikTok](block-integrations/ayrshare/post_to_tiktok.md#post-to-tiktok) | Post to TikTok using Ayrshare |
| [Post To X](block-integrations/ayrshare/post_to_x.md#post-to-x) | Post to X / Twitter using Ayrshare |
| [Post To YouTube](block-integrations/ayrshare/post_to_youtube.md#post-to-youtube) | Post to YouTube using Ayrshare |
| [Publish To Medium](block-integrations/misc.md#publish-to-medium) | Publishes a post to Medium |
| [Read Discord Messages](block-integrations/discord/bot_blocks.md#read-discord-messages) | Reads new messages from a Discord channel using a bot token and triggers when a new message is posted |
| [Reddit Get My Posts](block-integrations/misc.md#reddit-get-my-posts) | Fetch posts created by the authenticated Reddit user (you) |
| [Remove Reddit Post](block-integrations/misc.md#remove-reddit-post) | Removes a Reddit post or comment as a moderator |
| [Reply To Discord Message](block-integrations/discord/bot_blocks.md#reply-to-discord-message) | Replies to a specific Discord message |
| [Reply To Reddit Comment](block-integrations/misc.md#reply-to-reddit-comment) | Reply to a specific Reddit comment |
| [Reply To Telegram Message](block-integrations/telegram/blocks.md#reply-to-telegram-message) | Reply to a specific message in a Telegram chat |
| [Search Reddit](block-integrations/misc.md#search-reddit) | Search Reddit for posts matching a query |
| [Send Discord DM](block-integrations/discord/bot_blocks.md#send-discord-dm) | Sends a direct message to a Discord user using their user ID |
| [Send Discord Embed](block-integrations/discord/bot_blocks.md#send-discord-embed) | Sends a rich embed message to a Discord channel |
| [Send Discord File](block-integrations/discord/bot_blocks.md#send-discord-file) | Sends a file attachment to a Discord channel |
| [Send Discord Message](block-integrations/discord/bot_blocks.md#send-discord-message) | Sends a message to a Discord channel using a bot token |
| [Send Mod Mail](block-integrations/misc.md#send-mod-mail) | Sends a modmail message from a subreddit to a user |
| [Send Reddit Message](block-integrations/misc.md#send-reddit-message) | Send a private message (DM) to a Reddit user |
| [Send Slack Message](block-integrations/slack/blocks.md#send-slack-message) | Send a text message to any Slack channel, DM, or thread |
| [Send Telegram Audio](block-integrations/telegram/blocks.md#send-telegram-audio) | Send an audio file to a Telegram chat |
| [Send Telegram Document](block-integrations/telegram/blocks.md#send-telegram-document) | Send a document (any file type) to a Telegram chat |
| [Send Telegram Message](block-integrations/telegram/blocks.md#send-telegram-message) | Send a text message to a Telegram chat |
| [Send Telegram Photo](block-integrations/telegram/blocks.md#send-telegram-photo) | Send a photo to a Telegram chat |
| [Send Telegram Video](block-integrations/telegram/blocks.md#send-telegram-video) | Send a video to a Telegram chat |
| [Send Telegram Voice](block-integrations/telegram/blocks.md#send-telegram-voice) | Send a voice message to a Telegram chat |
| [Telegram Message Reaction Trigger](block-integrations/telegram/triggers.md#telegram-message-reaction-trigger) | Triggers when a reaction to a message is changed |
| [Telegram Message Trigger](block-integrations/telegram/triggers.md#telegram-message-trigger) | Triggers when a message is received or edited in your Telegram bot |
| [Transcribe Youtube Video](block-integrations/misc.md#transcribe-youtube-video) | Transcribes a YouTube video using a proxy |
| [Twitter Add List Member](block-integrations/twitter/list_members.md#twitter-add-list-member) | This block adds a specified user to a Twitter List owned by the authenticated user |
| [Twitter Bookmark Tweet](block-integrations/twitter/bookmark.md#twitter-bookmark-tweet) | This block bookmarks a tweet on Twitter |
| [Twitter Create List](block-integrations/twitter/manage_lists.md#twitter-create-list) | This block creates a new Twitter List for the authenticated user |
| [Twitter Delete List](block-integrations/twitter/manage_lists.md#twitter-delete-list) | This block deletes a specified Twitter List owned by the authenticated user |
| [Twitter Delete Tweet](block-integrations/twitter/manage.md#twitter-delete-tweet) | This block deletes a tweet on Twitter |
| [Twitter Follow List](block-integrations/twitter/list_follows.md#twitter-follow-list) | This block follows a specified Twitter list for the authenticated user |
| [Twitter Follow User](block-integrations/twitter/follows.md#twitter-follow-user) | This block follows a specified Twitter user |
| [Twitter Get Blocked Users](block-integrations/twitter/blocks.md#twitter-get-blocked-users) | This block retrieves a list of users blocked by the authenticating user |
| [Twitter Get Bookmarked Tweets](block-integrations/twitter/bookmark.md#twitter-get-bookmarked-tweets) | This block retrieves bookmarked tweets from Twitter |
| [Twitter Get Followers](block-integrations/twitter/follows.md#twitter-get-followers) | This block retrieves followers of a specified Twitter user |
| [Twitter Get Following](block-integrations/twitter/follows.md#twitter-get-following) | This block retrieves the users that a specified Twitter user is following |
| [Twitter Get Home Timeline](block-integrations/twitter/timeline.md#twitter-get-home-timeline) | This block retrieves the authenticated user's home timeline |
| [Twitter Get Liked Tweets](block-integrations/twitter/like.md#twitter-get-liked-tweets) | This block gets information about tweets liked by a user |
| [Twitter Get Liking Users](block-integrations/twitter/like.md#twitter-get-liking-users) | This block gets information about users who liked a tweet |
| [Twitter Get List](block-integrations/twitter/list_lookup.md#twitter-get-list) | This block retrieves information about a specified Twitter List |
| [Twitter Get List Members](block-integrations/twitter/list_members.md#twitter-get-list-members) | This block retrieves the members of a specified Twitter List |
| [Twitter Get List Memberships](block-integrations/twitter/list_members.md#twitter-get-list-memberships) | This block retrieves all Lists that a specified user is a member of |
| [Twitter Get List Tweets](block-integrations/twitter/list_tweets_lookup.md#twitter-get-list-tweets) | This block retrieves tweets from a specified Twitter list |
| [Twitter Get Muted Users](block-integrations/twitter/mutes.md#twitter-get-muted-users) | This block gets a list of users muted by the authenticating user |
| [Twitter Get Owned Lists](block-integrations/twitter/list_lookup.md#twitter-get-owned-lists) | This block retrieves all Lists owned by a specified Twitter user |
| [Twitter Get Pinned Lists](block-integrations/twitter/pinned_lists.md#twitter-get-pinned-lists) | This block returns the Lists pinned by the authenticated user |
| [Twitter Get Quote Tweets](block-integrations/twitter/quote.md#twitter-get-quote-tweets) | This block gets quote tweets for a specific tweet |
| [Twitter Get Retweeters](block-integrations/twitter/retweet.md#twitter-get-retweeters) | This block gets information about who has retweeted a tweet |
| [Twitter Get Space Buyers](block-integrations/twitter/spaces_lookup.md#twitter-get-space-buyers) | This block retrieves a list of users who purchased tickets to a Twitter Space |
| [Twitter Get Space By Id](block-integrations/twitter/spaces_lookup.md#twitter-get-space-by-id) | This block retrieves information about a single Twitter Space |
| [Twitter Get Space Tweets](block-integrations/twitter/spaces_lookup.md#twitter-get-space-tweets) | This block retrieves tweets shared in a Twitter Space |
| [Twitter Get Spaces](block-integrations/twitter/spaces_lookup.md#twitter-get-spaces) | This block retrieves information about multiple Twitter Spaces |
| [Twitter Get Tweet](block-integrations/twitter/tweet_lookup.md#twitter-get-tweet) | This block retrieves information about a specific Tweet |
| [Twitter Get Tweets](block-integrations/twitter/tweet_lookup.md#twitter-get-tweets) | This block retrieves information about multiple Tweets |
| [Twitter Get User](block-integrations/twitter/user_lookup.md#twitter-get-user) | This block retrieves information about a specified Twitter user |
| [Twitter Get User Mentions](block-integrations/twitter/timeline.md#twitter-get-user-mentions) | This block retrieves Tweets mentioning a specific user |
| [Twitter Get User Tweets](block-integrations/twitter/timeline.md#twitter-get-user-tweets) | This block retrieves Tweets composed by a single user |
| [Twitter Get Users](block-integrations/twitter/user_lookup.md#twitter-get-users) | This block retrieves information about multiple Twitter users |
| [Twitter Hide Reply](block-integrations/twitter/hide.md#twitter-hide-reply) | This block hides a reply to a tweet |
| [Twitter Like Tweet](block-integrations/twitter/like.md#twitter-like-tweet) | This block likes a tweet |
| [Twitter Mute User](block-integrations/twitter/mutes.md#twitter-mute-user) | This block mutes a specified Twitter user |
| [Twitter Pin List](block-integrations/twitter/pinned_lists.md#twitter-pin-list) | This block allows the authenticated user to pin a specified List |
| [Twitter Post Tweet](block-integrations/twitter/manage.md#twitter-post-tweet) | This block posts a tweet on Twitter |
| [Twitter Remove Bookmark Tweet](block-integrations/twitter/bookmark.md#twitter-remove-bookmark-tweet) | This block removes a bookmark from a tweet on Twitter |
| [Twitter Remove List Member](block-integrations/twitter/list_members.md#twitter-remove-list-member) | This block removes a specified user from a Twitter List owned by the authenticated user |
| [Twitter Remove Retweet](block-integrations/twitter/retweet.md#twitter-remove-retweet) | This block removes a retweet on Twitter |
| [Twitter Retweet](block-integrations/twitter/retweet.md#twitter-retweet) | This block retweets a tweet on Twitter |
| [Twitter Search Recent Tweets](block-integrations/twitter/manage.md#twitter-search-recent-tweets) | This block searches all public Tweets in Twitter history |
| [Twitter Search Spaces](block-integrations/twitter/search_spaces.md#twitter-search-spaces) | This block searches for Twitter Spaces based on specified terms |
| [Twitter Unfollow List](block-integrations/twitter/list_follows.md#twitter-unfollow-list) | This block unfollows a specified Twitter list for the authenticated user |
| [Twitter Unfollow User](block-integrations/twitter/follows.md#twitter-unfollow-user) | This block unfollows a specified Twitter user |
| [Twitter Unhide Reply](block-integrations/twitter/hide.md#twitter-unhide-reply) | This block unhides a reply to a tweet |
| [Twitter Unlike Tweet](block-integrations/twitter/like.md#twitter-unlike-tweet) | This block unlikes a tweet |
| [Twitter Unmute User](block-integrations/twitter/mutes.md#twitter-unmute-user) | This block unmutes a specified Twitter user |
| [Twitter Unpin List](block-integrations/twitter/pinned_lists.md#twitter-unpin-list) | This block allows the authenticated user to unpin a specified List |
| [Twitter Update List](block-integrations/twitter/manage_lists.md#twitter-update-list) | This block updates a specified Twitter List owned by the authenticated user |
| [Unban Subreddit User](block-integrations/misc.md#unban-subreddit-user) | Unbans a user from a subreddit |
| [Word Press Create Post](block-integrations/wordpress/blog.md#word-press-create-post) | Create a new post on WordPress |
| [Word Press Get All Posts](block-integrations/wordpress/blog.md#word-press-get-all-posts) | Fetch all posts from WordPress |

## Communication

| Block Name | Description |
|------------|-------------|
| [Agent Mail Create Draft](block-integrations/agent_mail/drafts.md#agent-mail-create-draft) | Create a draft email for review or scheduled sending |
| [Agent Mail Create Inbox](block-integrations/agent_mail/inbox.md#agent-mail-create-inbox) | Create a new email inbox for an AI agent via AgentMail |
| [Agent Mail Create List Entry](block-integrations/agent_mail/lists.md#agent-mail-create-list-entry) | Add an email address or domain to an allow/block list |
| [Agent Mail Create Pod](block-integrations/agent_mail/pods.md#agent-mail-create-pod) | Create a new pod for multi-tenant customer isolation |
| [Agent Mail Create Pod Inbox](block-integrations/agent_mail/pods.md#agent-mail-create-pod-inbox) | Create a new email inbox within a pod |
| [Agent Mail Delete Draft](block-integrations/agent_mail/drafts.md#agent-mail-delete-draft) | Delete a draft or cancel a scheduled email |
| [Agent Mail Delete Inbox](block-integrations/agent_mail/inbox.md#agent-mail-delete-inbox) | Permanently delete an AgentMail inbox and all its messages, threads, and drafts |
| [Agent Mail Delete Inbox Thread](block-integrations/agent_mail/threads.md#agent-mail-delete-inbox-thread) | Permanently delete a conversation thread and all its messages |
| [Agent Mail Delete List Entry](block-integrations/agent_mail/lists.md#agent-mail-delete-list-entry) | Remove an email address or domain from an allow/block list to stop filtering it |
| [Agent Mail Delete Pod](block-integrations/agent_mail/pods.md#agent-mail-delete-pod) | Permanently delete a pod |
| [Agent Mail Forward Message](block-integrations/agent_mail/messages.md#agent-mail-forward-message) | Forward an email message to one or more recipients |
| [Agent Mail Get Draft](block-integrations/agent_mail/drafts.md#agent-mail-get-draft) | Retrieve a draft email to review its contents, recipients, and scheduled send status |
| [Agent Mail Get Inbox](block-integrations/agent_mail/inbox.md#agent-mail-get-inbox) | Retrieve details of an existing AgentMail inbox including its email address, display name, and configuration |
| [Agent Mail Get Inbox Thread](block-integrations/agent_mail/threads.md#agent-mail-get-inbox-thread) | Retrieve a conversation thread with all its messages |
| [Agent Mail Get List Entry](block-integrations/agent_mail/lists.md#agent-mail-get-list-entry) | Check if an email address or domain is in an allow/block list |
| [Agent Mail Get Message](block-integrations/agent_mail/messages.md#agent-mail-get-message) | Retrieve a specific email message by ID |
| [Agent Mail Get Message Attachment](block-integrations/agent_mail/attachments.md#agent-mail-get-message-attachment) | Download a file attachment from an email message |
| [Agent Mail Get Org Thread](block-integrations/agent_mail/threads.md#agent-mail-get-org-thread) | Retrieve a conversation thread by ID from anywhere in the organization, without needing the inbox ID |
| [Agent Mail Get Pod](block-integrations/agent_mail/pods.md#agent-mail-get-pod) | Retrieve details of an existing pod including its client_id mapping and metadata |
| [Agent Mail Get Thread Attachment](block-integrations/agent_mail/attachments.md#agent-mail-get-thread-attachment) | Download a file attachment from a conversation thread |
| [Agent Mail List Drafts](block-integrations/agent_mail/drafts.md#agent-mail-list-drafts) | List drafts in an AgentMail inbox |
| [Agent Mail List Entries](block-integrations/agent_mail/lists.md#agent-mail-list-entries) | List all entries in an AgentMail allow/block list |
| [Agent Mail List Inbox Threads](block-integrations/agent_mail/threads.md#agent-mail-list-inbox-threads) | List all conversation threads in an AgentMail inbox |
| [Agent Mail List Inboxes](block-integrations/agent_mail/inbox.md#agent-mail-list-inboxes) | List all email inboxes in your AgentMail organization with pagination support |
| [Agent Mail List Messages](block-integrations/agent_mail/messages.md#agent-mail-list-messages) | List messages in an AgentMail inbox |
| [Agent Mail List Org Drafts](block-integrations/agent_mail/drafts.md#agent-mail-list-org-drafts) | List all drafts across every inbox in your organization |
| [Agent Mail List Org Threads](block-integrations/agent_mail/threads.md#agent-mail-list-org-threads) | List threads across ALL inboxes in your organization |
| [Agent Mail List Pod Drafts](block-integrations/agent_mail/pods.md#agent-mail-list-pod-drafts) | List all drafts across all inboxes within a pod |
| [Agent Mail List Pod Inboxes](block-integrations/agent_mail/pods.md#agent-mail-list-pod-inboxes) | List all inboxes within a pod |
| [Agent Mail List Pod Threads](block-integrations/agent_mail/pods.md#agent-mail-list-pod-threads) | List all conversation threads across all inboxes within a pod |
| [Agent Mail List Pods](block-integrations/agent_mail/pods.md#agent-mail-list-pods) | List all tenant pods in your organization |
| [Agent Mail Reply To Message](block-integrations/agent_mail/messages.md#agent-mail-reply-to-message) | Reply to an existing email in the same conversation thread |
| [Agent Mail Send Draft](block-integrations/agent_mail/drafts.md#agent-mail-send-draft) | Send a draft immediately, converting it into a delivered message |
| [Agent Mail Send Message](block-integrations/agent_mail/messages.md#agent-mail-send-message) | Send a new email from an AgentMail inbox |
| [Agent Mail Update Draft](block-integrations/agent_mail/drafts.md#agent-mail-update-draft) | Update a draft's content, recipients, or scheduled send time |
| [Agent Mail Update Inbox](block-integrations/agent_mail/inbox.md#agent-mail-update-inbox) | Update the display name of an AgentMail inbox |
| [Agent Mail Update Message](block-integrations/agent_mail/messages.md#agent-mail-update-message) | Add or remove labels on an email message |
| [Baas Bot Join Meeting](block-integrations/baas/bots.md#baas-bot-join-meeting) | Deploy a bot to join and record a meeting |
| [Baas Bot Leave Meeting](block-integrations/baas/bots.md#baas-bot-leave-meeting) | Remove a bot from an ongoing meeting |
| [Facebook Get New Conversations](block-integrations/facebook/conversations.md#facebook-get-new-conversations) | Get the Messenger conversations in which somebody wrote to your Facebook Page since the last check, with who they are, what was said and whether your Page has answered |
| [Facebook Send Message](block-integrations/facebook/messages.md#facebook-send-message) | Send a Messenger message from your Facebook Page to somebody who wrote to it in the last 24 hours |
| [Facebook Send Private Reply](block-integrations/facebook/messages.md#facebook-send-private-reply) | Send a private Messenger message from your Facebook Page to somebody who commented on one of its posts |
| [Gmail Add Label](block-integrations/google/gmail.md#gmail-add-label) | A block that adds a label to a specific email message in Gmail, creating the label if it doesn't exist |
| [Gmail Create Draft](block-integrations/google/gmail.md#gmail-create-draft) | Create draft emails in Gmail with automatic HTML detection and proper text formatting |
| [Gmail Draft Reply](block-integrations/google/gmail.md#gmail-draft-reply) | Create draft replies to Gmail threads with automatic HTML detection and proper text formatting |
| [Gmail Forward](block-integrations/google/gmail.md#gmail-forward) | Forward Gmail messages to other recipients with automatic HTML detection and proper formatting |
| [Gmail Get Profile](block-integrations/google/gmail.md#gmail-get-profile) | Get the authenticated user's Gmail profile details including email address and message statistics |
| [Gmail Get Thread](block-integrations/google/gmail.md#gmail-get-thread) | A block that retrieves an entire Gmail thread (email conversation) by ID, returning all messages with decoded bodies for reading complete conversations |
| [Gmail List Labels](block-integrations/google/gmail.md#gmail-list-labels) | A block that retrieves all labels (categories) from a Gmail account for organizing and categorizing emails |
| [Gmail Read](block-integrations/google/gmail.md#gmail-read) | A block that retrieves and reads emails from a Gmail account based on search criteria, returning detailed message information including subject, sender, body, and attachments |
| [Gmail Remove Label](block-integrations/google/gmail.md#gmail-remove-label) | A block that removes a label from a specific email message in a Gmail account |
| [Gmail Reply](block-integrations/google/gmail.md#gmail-reply) | Reply to Gmail threads with automatic HTML detection and proper text formatting |
| [Gmail Send](block-integrations/google/gmail.md#gmail-send) | Send emails via Gmail with automatic HTML detection and proper text formatting |
| [Google Business Profile Reply To Review](block-integrations/google/business_profile_reviews.md#google-business-profile-reply-to-review) | Posts the business's public reply to a Google review, or replaces the reply already there |
| [Hub Spot Engagement](block-integrations/hubspot/engagement.md#hub-spot-engagement) | Manages HubSpot engagements - sends emails and tracks engagement metrics |
| [Instagram Send Private Reply](block-integrations/instagram/messages.md#instagram-send-private-reply) | Send a direct message to somebody who commented on your Instagram post or reel |
| [Outlook Create Draft](block-integrations/outlook/write_mail.md#outlook-create-draft) | Save an email in your Outlook Drafts folder, with files if you like, for you to check and send yourself |
| [Outlook Draft Reply](block-integrations/outlook/answer_mail.md#outlook-draft-reply) | Write a reply to an email and save it in your Outlook Drafts folder, in the same conversation and with the original quoted below, for you to check and send yourself |
| [Outlook Find Emails](block-integrations/outlook/read_mail.md#outlook-find-emails) | Find and read Outlook emails by words, sender, folder, date or unread status |
| [Outlook Forward](block-integrations/outlook/forward_mail.md#outlook-forward) | Forward an Outlook email to other people, with its files and a note of your own |
| [Outlook Get Conversation](block-integrations/outlook/read_mail.md#outlook-get-conversation) | Read a whole Outlook email conversation, oldest message first, from every folder including Sent Items |
| [Outlook List Folders](block-integrations/outlook/organize_mail.md#outlook-list-folders) | List the folders in your Outlook mailbox, with how many messages and unread messages each one holds |
| [Outlook Mark Read](block-integrations/outlook/organize_mail.md#outlook-mark-read) | Mark an Outlook email as read or unread |
| [Outlook Move Email](block-integrations/outlook/organize_mail.md#outlook-move-email) | Move an Outlook email to another folder, such as Archive or one of your own |
| [Outlook Reply](block-integrations/outlook/answer_mail.md#outlook-reply) | Reply to an email in Outlook, in the same conversation and with the original quoted below |
| [Outlook Send Email](block-integrations/outlook/write_mail.md#outlook-send-email) | Send an email from your Outlook account, with files if you like |
| [Quick Books Send Invoice](block-integrations/quickbooks/invoices.md#quick-books-send-invoice) | Email a QuickBooks Online invoice to the customer, with QuickBooks' link to view and pay it |
| [Send Email To Me](block-integrations/communication.md#send-email-to-me) | Email yourself: sends a message to your own inbox, at your account's email address, from the platform, with no email account to sign in to |
| [Square Publish Invoice](block-integrations/square/invoices.md#square-publish-invoice) | Publish a draft Square invoice |
| [Xero Send Invoice](block-integrations/xero/invoices.md#xero-send-invoice) | Email a Xero sales invoice to the customer's email address and to the contact people set to receive invoices, using the organisation's invoice email template |
| [Zendesk Add Internal Note](block-integrations/zendesk/comments.md#zendesk-add-internal-note) | Add an internal note to a Zendesk ticket: Zendesk agents see it, the requester does not |
| [Zendesk Create Ticket](block-integrations/zendesk/tickets.md#zendesk-create-ticket) | Create a Zendesk ticket with a subject and first message, for a requester by email, whom the account's triggers may email |
| [Zendesk Get Ticket](block-integrations/zendesk/tickets.md#zendesk-get-ticket) | Get a Zendesk ticket with its replies and internal notes, and the requester's ID |
| [Zendesk List View Tickets](block-integrations/zendesk/tickets.md#zendesk-list-view-tickets) | List the tickets in a Zendesk view, such as 'Unassigned tickets' or a team's queue |
| [Zendesk Reply To Ticket](block-integrations/zendesk/comments.md#zendesk-reply-to-ticket) | Post a public reply on a Zendesk ticket |
| [Zendesk Search Tickets](block-integrations/zendesk/tickets.md#zendesk-search-tickets) | Search a Zendesk account's tickets with Zendesk's search syntax, such as status:open, and words from the ticket |
| [Zendesk Update Ticket](block-integrations/zendesk/tickets.md#zendesk-update-ticket) | Set a Zendesk ticket's status, priority or assignee |

## Developer Tools

| Block Name | Description |
|------------|-------------|
| [AllQuiet Create Incident](block-integrations/allquiet/incidents.md#allquiet-create-incident) | Creates an incident in All Quiet and pages the on-call responder |
| [AllQuiet Get Incident](block-integrations/allquiet/incident_search.md#allquiet-get-incident) | Fetches a single All Quiet incident by ID |
| [AllQuiet Get On Call](block-integrations/allquiet/on_call.md#allquiet-get-on-call) | Looks up who is on call in All Quiet, now or at a given time |
| [AllQuiet Incident Trigger](block-integrations/allquiet/triggers.md#allquiet-incident-trigger) | Triggers a graph when All Quiet posts an incident to this webhook |
| [AllQuiet List Incidents](block-integrations/allquiet/incident_search.md#allquiet-list-incidents) | Searches All Quiet incidents by status, severity, team or text |
| [AllQuiet List Teams](block-integrations/allquiet/teams.md#allquiet-list-teams) | Lists All Quiet teams and their IDs |
| [AllQuiet Update Incident](block-integrations/allquiet/incidents.md#allquiet-update-incident) | Investigates, resolves, escalates or comments on an All Quiet incident |
| [Conductor Create Session](block-integrations/conductor/create_session.md#conductor-create-session) | Start a new agent session (chat) in an existing Conductor workspace, optionally with a first prompt, and optionally wait for the agent's reply |
| [Conductor Create Workspace](block-integrations/conductor/create_workspace.md#conductor-create-workspace) | Create a Conductor cloud workspace for a project or repository, optionally start its agent with a prompt and wait for the reply |
| [Conductor Get Account](block-integrations/conductor/account.md#conductor-get-account) | Get an overview of your Conductor account in one call: who you are, the projects (repositories) you can open workspaces in, your sections and your routines |
| [Conductor Get Session](block-integrations/conductor/get_session.md#conductor-get-session) | Get a Conductor agent session: its details, whether the agent is idle, working or errored, and recent transcript messages |
| [Conductor Get Workspace](block-integrations/conductor/get_workspace.md#conductor-get-workspace) | Get everything about one Conductor workspace: details, current status, shared preview URL and its agent sessions |
| [Conductor List Workspaces](block-integrations/conductor/list_workspaces.md#conductor-list-workspaces) | List Conductor workspaces, optionally filtered by project, state, name, repository, creator or activity date |
| [Conductor Manage Routine](block-integrations/conductor/routines.md#conductor-manage-routine) | Create a Conductor routine (a saved prompt that runs a fresh agent in a project whenever its webhook URL is called) or rotate a routine's webhook secret |
| [Conductor Manage Section](block-integrations/conductor/sections.md#conductor-manage-section) | Create or delete a Conductor cloud section |
| [Conductor Manage Session](block-integrations/conductor/manage_session.md#conductor-manage-session) | Rename, cancel or archive a Conductor agent session |
| [Conductor Manage Workspace](block-integrations/conductor/manage_workspace.md#conductor-manage-workspace) | Change a Conductor workspace: rename it, archive, unarchive or sleep it, share or stop sharing a port at its public preview URL, or move it into a section |
| [Conductor Send Message](block-integrations/conductor/send_message.md#conductor-send-message) | Send a prompt to a Conductor agent session and, by default, wait for the agent to finish and return its reply |
| [Exa Code Context](block-integrations/exa/code_context.md#exa-code-context) | Legacy: Exa no longer documents its code context API; for new workflows use the Exa Search block, which Exa's Code & Docs guide recommends (e |
| [Execute Code](block-integrations/misc.md#execute-code) | Executes code in a sandbox environment with internet access |
| [Execute Code Step](block-integrations/misc.md#execute-code-step) | Execute code in a previously instantiated sandbox |
| [Get Google Developer Docs](block-integrations/google/developer_docs.md#get-google-developer-docs) | Get whole pages of Google's developer documentation as Markdown, up to 20 at a time |
| [Github Add Label](block-integrations/github/issues.md#github-add-label) | A block that adds a label to a GitHub issue or pull request for categorization and organization |
| [Github Assign Issue](block-integrations/github/issues.md#github-assign-issue) | A block that assigns a GitHub user to an issue for task ownership and tracking |
| [Github Assign PR Reviewer](block-integrations/github/pull_requests.md#github-assign-pr-reviewer) | This block assigns a reviewer to a specified GitHub pull request |
| [Github Comment](block-integrations/github/issues.md#github-comment) | A block that posts comments on GitHub issues or pull requests using the GitHub API |
| [Github Compare Branches](block-integrations/github/repo_branches.md#github-compare-branches) | This block compares two branches or commits in a GitHub repository |
| [Github Create Check Run](block-integrations/github/checks.md#github-create-check-run) | Creates a new check run for a specific commit in a GitHub repository |
| [Github Create Comment Object](block-integrations/github/reviews.md#github-create-comment-object) | Creates a comment object for use with GitHub blocks |
| [Github Create File](block-integrations/github/repo_files.md#github-create-file) | This block creates a new file in a GitHub repository |
| [Github Create PR Review](block-integrations/github/reviews.md#github-create-pr-review) | This block creates a review on a GitHub pull request with optional inline comments |
| [Github Create Repository](block-integrations/github/repo.md#github-create-repository) | This block creates a new GitHub repository |
| [Github Create Status](block-integrations/github/statuses.md#github-create-status) | Creates a new commit status in a GitHub repository |
| [Github Delete Branch](block-integrations/github/repo_branches.md#github-delete-branch) | This block deletes a specified branch |
| [Github Discussion Trigger](block-integrations/github/triggers.md#github-discussion-trigger) | This block triggers on GitHub Discussions events |
| [Github Fork Repository](block-integrations/github/repo.md#github-fork-repository) | This block forks a GitHub repository to your account or an organization |
| [Github Get CI Results](block-integrations/github/ci.md#github-get-ci-results) | This block gets CI results for a commit or PR, with optional search for specific errors/warnings in logs |
| [Github Get Notification Thread](block-integrations/github/notifications.md#github-get-notification-thread) | This block fetches a single GitHub notification thread |
| [Github Get PR Review Comments](block-integrations/github/reviews.md#github-get-pr-review-comments) | This block gets up to the first 1,000 review comments from a GitHub pull request or from a specific review |
| [Github Get Repository Info](block-integrations/github/repo.md#github-get-repository-info) | This block retrieves metadata about a GitHub repository |
| [Github Get Repository Traffic](block-integrations/github/traffic.md#github-get-repository-traffic) | Get a GitHub repository's views and clones over the last 14 days, with unique visitors and cloners, plus its top referring sites and most viewed pages |
| [Github Get Repository Tree](block-integrations/github/repo_files.md#github-get-repository-tree) | This block lists the entire file tree of a GitHub repository recursively |
| [Github Get User Info](block-integrations/github/users.md#github-get-user-info) | This block fetches information about a GitHub user, or about the authenticated user (yourself) if no username is given |
| [Github Issues Trigger](block-integrations/github/triggers.md#github-issues-trigger) | This block triggers on GitHub issues events |
| [Github List Branches](block-integrations/github/repo_branches.md#github-list-branches) | This block lists all branches for a specified GitHub repository |
| [Github List Comments](block-integrations/github/issues.md#github-list-comments) | A block that retrieves all comments from a GitHub issue or pull request, including comment metadata and content |
| [Github List Commits](block-integrations/github/commits.md#github-list-commits) | This block lists commits on a branch in a GitHub repository |
| [Github List Discussions](block-integrations/github/repo.md#github-list-discussions) | This block lists recent discussions for a specified GitHub repository |
| [Github List Issues](block-integrations/github/issues.md#github-list-issues) | A block that retrieves a list of issues from a GitHub repository with their titles and URLs |
| [Github List Notifications](block-integrations/github/notifications.md#github-list-notifications) | This block lists GitHub notifications for the authenticated user, e |
| [Github List PR Reviewers](block-integrations/github/pull_requests.md#github-list-pr-reviewers) | This block lists the requested reviewers for a specified GitHub pull request, optionally including users who have already submitted a review |
| [Github List PR Reviews](block-integrations/github/reviews.md#github-list-pr-reviews) | This block lists all reviews for a specified GitHub pull request |
| [Github List Pull Requests](block-integrations/github/pull_requests.md#github-list-pull-requests) | This block lists all pull requests for a specified GitHub repository |
| [Github List Releases](block-integrations/github/repo.md#github-list-releases) | This block lists releases for a specified GitHub repository, optionally filtered by type and date range |
| [Github List Stargazers](block-integrations/github/repo.md#github-list-stargazers) | This block lists all users who have starred a specified GitHub repository |
| [Github List Tags](block-integrations/github/repo.md#github-list-tags) | This block lists all tags for a specified GitHub repository |
| [Github Make Branch](block-integrations/github/repo_branches.md#github-make-branch) | This block creates a new branch from a specified source branch |
| [Github Make Issue](block-integrations/github/issues.md#github-make-issue) | A block that creates new issues on GitHub repositories with a title and body content |
| [Github Make Pull Request](block-integrations/github/pull_requests.md#github-make-pull-request) | This block creates a new pull request on a specified GitHub repository |
| [Github Mark Notification Thread As Done](block-integrations/github/notifications.md#github-mark-notification-thread-as-done) | This block marks a GitHub notification thread as done, removing it from the notification inbox |
| [Github Mark Notification Thread As Read](block-integrations/github/notifications.md#github-mark-notification-thread-as-read) | This block marks a single GitHub notification thread as read |
| [Github Mark Notifications As Read](block-integrations/github/notifications.md#github-mark-notifications-as-read) | This block marks all GitHub notifications as read, optionally scoped to a single repository |
| [Github Merge Pull Request](block-integrations/github/pull_requests.md#github-merge-pull-request) | This block merges a pull request using merge, squash, or rebase |
| [Github Multi File Commit](block-integrations/github/commits.md#github-multi-file-commit) | This block creates a single commit with multiple file upsert/delete operations using the Git Trees API |
| [Github Pull Request Trigger](block-integrations/github/triggers.md#github-pull-request-trigger) | This block triggers on pull request events and outputs the event type and payload |
| [Github Read File](block-integrations/github/repo_files.md#github-read-file) | This block reads the content of a specified file from a GitHub repository |
| [Github Read Folder](block-integrations/github/repo_files.md#github-read-folder) | This block reads the content of a specified folder from a GitHub repository |
| [Github Read Issue](block-integrations/github/issues.md#github-read-issue) | A block that retrieves information about a specific GitHub issue, including its title, body content, and creator |
| [Github Read Pull Request](block-integrations/github/pull_requests.md#github-read-pull-request) | This block reads the body, title, user, changes, and full raw object of a specified GitHub pull request |
| [Github Release Trigger](block-integrations/github/triggers.md#github-release-trigger) | This block triggers on GitHub release events |
| [Github Remove Label](block-integrations/github/issues.md#github-remove-label) | A block that removes a label from a GitHub issue or pull request |
| [Github Resolve Review Discussion](block-integrations/github/reviews.md#github-resolve-review-discussion) | This block resolves or unresolves a review discussion thread on a GitHub pull request |
| [Github Search Code](block-integrations/github/repo_files.md#github-search-code) | This block searches for code in GitHub repositories |
| [Github Star Repository](block-integrations/github/repo.md#github-star-repository) | This block stars a GitHub repository |
| [Github Star Trigger](block-integrations/github/triggers.md#github-star-trigger) | This block triggers on GitHub star events |
| [Github Submit Pending Review](block-integrations/github/reviews.md#github-submit-pending-review) | This block submits a pending (draft) review on a GitHub pull request |
| [Github Unassign Issue](block-integrations/github/issues.md#github-unassign-issue) | A block that removes a user's assignment from a GitHub issue |
| [Github Unassign PR Reviewer](block-integrations/github/pull_requests.md#github-unassign-pr-reviewer) | This block unassigns a reviewer from a specified GitHub pull request |
| [Github Unsubscribe Notification Thread](block-integrations/github/notifications.md#github-unsubscribe-notification-thread) | This block unsubscribes you from a GitHub notification thread, muting future notifications unless you are mentioned again |
| [Github Update Check Run](block-integrations/github/checks.md#github-update-check-run) | Updates an existing check run in a GitHub repository |
| [Github Update Comment](block-integrations/github/issues.md#github-update-comment) | A block that updates an existing comment on a GitHub issue or pull request |
| [Github Update File](block-integrations/github/repo_files.md#github-update-file) | This block updates an existing file in a GitHub repository |
| [Instantiate Code Sandbox](block-integrations/misc.md#instantiate-code-sandbox) | Instantiate a sandbox environment with internet access in which you can execute code with the Execute Code Step block |
| [MCP Tool](block-integrations/mcp/block.md#mcp-tool) | Connect to any MCP server and execute its tools |
| [Search Google Developer Docs](block-integrations/google/developer_docs.md#search-google-developer-docs) | Search Google's developer documentation and return the best-matching passages with links to their pages |
| [Search Google Maps Platform Docs](block-integrations/google/maps_platform_docs.md#search-google-maps-platform-docs) | Search Google Maps Platform documentation and code samples and return the best-matching passages with their source links |
| [Slant3D Order Webhook](block-integrations/slant3d/webhook.md#slant3d-order-webhook) | This block triggers on Slant3D order status updates and outputs the event details, including tracking information when orders are shipped |
| [Treg Call Tool](block-integrations/treg/call_tool.md#treg-call-tool) | Call any of Treg's 4,000+ tools by id (SEO, social, ads, people and company data, scraping, generation), or a tool your Treg team registered |
| [Treg Get Tool](block-integrations/treg/catalog.md#treg-get-tool) | Look up one Treg tool before calling it: the inputs it takes, its price, and every other provider of the same job |
| [Treg Search Catalog](block-integrations/treg/catalog.md#treg-search-catalog) | Search Treg's catalog of 4,000+ tools by the job you need done, with each tool's price and success rate |

## Media Generation

| Block Name | Description |
|------------|-------------|
| [Add Audio To Video](block-integrations/video/add_audio.md#add-audio-to-video) | Block to attach an audio file to a video file using moviepy |
| [Loop Video](block-integrations/video/loop.md#loop-video) | Block to loop a video to a given duration or number of repeats |
| [Media Duration](block-integrations/video/duration.md#media-duration) | Block to get the duration of a media file |
| [Video Clip](block-integrations/video/clip.md#video-clip) | Extract a time segment from a video |
| [Video Concat](block-integrations/video/concat.md#video-concat) | Merge multiple video clips into one continuous video |
| [Video Download](block-integrations/video/download.md#video-download) | Download video from URL (YouTube, Vimeo, news sites, direct links) |
| [Video Text Overlay](block-integrations/video/text_overlay.md#video-text-overlay) | Add text overlay/caption to video |

## Productivity

| Block Name | Description |
|------------|-------------|
| [Asana Add Comment](block-integrations/asana/comments.md#asana-add-comment) | Add a comment to an Asana task |
| [Asana Complete Task](block-integrations/asana/tasks.md#asana-complete-task) | Mark an Asana task complete, or reopen a completed one |
| [Asana Create Subtask](block-integrations/asana/tasks.md#asana-create-subtask) | Create a subtask under an Asana task, with a title, description, assignee and due date |
| [Asana Create Task](block-integrations/asana/tasks.md#asana-create-task) | Create an Asana task with a title, description, assignee and due date, in a project (and section) or in a workspace |
| [Asana Get Task](block-integrations/asana/tasks.md#asana-get-task) | Get an Asana task: its title, description, assignee, due date, projects, parent and whether it is done |
| [Asana List Projects](block-integrations/asana/projects.md#asana-list-projects) | List the projects in an Asana workspace, with their IDs |
| [Asana List Sections](block-integrations/asana/projects.md#asana-list-sections) | List the sections of an Asana project: the columns of its board or the headings of its list |
| [Asana List Subtasks](block-integrations/asana/task_lists.md#asana-list-subtasks) | List the subtasks of an Asana task, done or not |
| [Asana List Tasks](block-integrations/asana/task_lists.md#asana-list-tasks) | List the open tasks in an Asana project or section, or the tasks assigned to someone in a workspace |
| [Asana List Users](block-integrations/asana/workspaces.md#asana-list-users) | List the people in an Asana workspace with their user IDs and emails, for choosing who a task is assigned to |
| [Asana List Workspaces](block-integrations/asana/workspaces.md#asana-list-workspaces) | List the Asana workspaces and organizations you belong to, with the IDs the other Asana blocks ask for |
| [Asana Move Task To Section](block-integrations/asana/projects.md#asana-move-task-to-section) | Move an Asana task to another section of its project, such as another column of a board |
| [Asana Search Tasks](block-integrations/asana/task_lists.md#asana-search-tasks) | Search an Asana workspace's tasks by text, assignee, project or section |
| [Asana Update Task](block-integrations/asana/tasks.md#asana-update-task) | Update an Asana task's title, description, assignee or due date, leaving the fields you leave blank as they are |
| [Deputy Create Shift](block-integrations/deputy/create_shift.md#deputy-create-shift) | Add a shift to a Deputy schedule as an unpublished draft |
| [Deputy List Employees](block-integrations/deputy/employees.md#deputy-list-employees) | List the employees in Deputy with their IDs and main location |
| [Deputy List Leave Requests](block-integrations/deputy/leave.md#deputy-list-leave-requests) | List the leave requests in Deputy that touch any of some days, with their dates and status |
| [Deputy List Locations](block-integrations/deputy/locations.md#deputy-list-locations) | List the locations in Deputy and the areas in each, whose IDs the other Deputy blocks take |
| [Deputy List Shifts](block-integrations/deputy/shifts.md#deputy-list-shifts) | List the shifts in Deputy that start on some days, open and draft ones included, by location or person |
| [Deputy List Timesheets](block-integrations/deputy/timesheets.md#deputy-list-timesheets) | List the timesheets in Deputy that start on some days, with hours and whether they are approved, by location or person |
| [Deputy Publish Shifts](block-integrations/deputy/publish_shifts.md#deputy-publish-shifts) | Publish draft shifts in Deputy, as they are there at that moment: staff can see them from then on, open ones can be claimed, and Deputy notifies people the way you choose |
| [Google Calendar Create Event](block-integrations/google/calendar.md#google-calendar-create-event) | This block creates a new event in Google Calendar with customizable parameters |
| [Notion Append To Page](block-integrations/notion/append_to_page.md#notion-append-to-page) | Add content to the end of an existing Notion page |
| [Notion Create Page](block-integrations/notion/create_page.md#notion-create-page) | Create a new page in Notion |
| [Notion Read Database](block-integrations/notion/read_database.md#notion-read-database) | Query a Notion database with optional filtering and sorting, returning structured entries |
| [Notion Read Page](block-integrations/notion/read_page.md#notion-read-page) | Read a Notion page by its ID and return its raw JSON |
| [Notion Read Page Markdown](block-integrations/notion/read_page_markdown.md#notion-read-page-markdown) | Read a Notion page and convert it to Markdown format with proper formatting for headings, lists, links, and rich text |
| [Notion Search](block-integrations/notion/search.md#notion-search) | Search your Notion workspace for pages and databases by text query |
| [Notion Update Page Properties](block-integrations/notion/update_page_properties.md#notion-update-page-properties) | Update an existing Notion page's properties, its title among them, its icon or cover, or whether it is in the trash |
| [Outlook Cancel Event](block-integrations/outlook/change_calendar.md#outlook-cancel-event) | Cancel an event you organized in Outlook |
| [Outlook Create Event](block-integrations/outlook/create_event.md#outlook-create-event) | Add an event to your Outlook calendar, with guests and a Teams meeting if you like |
| [Outlook Find Free Times](block-integrations/outlook/free_times.md#outlook-find-free-times) | Find the free times in your Outlook calendar, within the hours you offer, and when you are busy |
| [Outlook Update Event](block-integrations/outlook/change_calendar.md#outlook-update-event) | Change the title, time, length or place of an event you organized in Outlook, or invite more people |
| [Todoist Close Task](block-integrations/todoist/tasks.md#todoist-close-task) | Closes a task in Todoist |
| [Todoist Create Comment](block-integrations/todoist/comments.md#todoist-create-comment) | Creates a new comment on a Todoist task or project |
| [Todoist Create Label](block-integrations/todoist/labels.md#todoist-create-label) | Creates a new label in Todoist, It will not work if same name already exists |
| [Todoist Create Project](block-integrations/todoist/projects.md#todoist-create-project) | Creates a new project in Todoist |
| [Todoist Create Task](block-integrations/todoist/tasks.md#todoist-create-task) | Creates a new task in a Todoist project |
| [Todoist Delete Comment](block-integrations/todoist/comments.md#todoist-delete-comment) | Deletes a Todoist comment |
| [Todoist Delete Label](block-integrations/todoist/labels.md#todoist-delete-label) | Deletes a personal label in Todoist |
| [Todoist Delete Project](block-integrations/todoist/projects.md#todoist-delete-project) | Deletes a Todoist project and all its contents |
| [Todoist Delete Section](block-integrations/todoist/sections.md#todoist-delete-section) | Deletes a section and all its tasks from Todoist |
| [Todoist Delete Task](block-integrations/todoist/tasks.md#todoist-delete-task) | Deletes a task in Todoist |
| [Todoist Get Comment](block-integrations/todoist/comments.md#todoist-get-comment) | Get a single comment from Todoist |
| [Todoist Get Comments](block-integrations/todoist/comments.md#todoist-get-comments) | Get all comments for a Todoist task or project |
| [Todoist Get Label](block-integrations/todoist/labels.md#todoist-get-label) | Gets a personal label from Todoist by ID |
| [Todoist Get Project](block-integrations/todoist/projects.md#todoist-get-project) | Gets details for a specific Todoist project |
| [Todoist Get Section](block-integrations/todoist/sections.md#todoist-get-section) | Gets a single section by ID from Todoist |
| [Todoist Get Shared Labels](block-integrations/todoist/labels.md#todoist-get-shared-labels) | Gets all shared labels from Todoist |
| [Todoist Get Task](block-integrations/todoist/tasks.md#todoist-get-task) | Get an active task from Todoist |
| [Todoist Get Tasks](block-integrations/todoist/tasks.md#todoist-get-tasks) | Get active tasks from Todoist |
| [Todoist List Collaborators](block-integrations/todoist/projects.md#todoist-list-collaborators) | Gets all collaborators for a specific Todoist project |
| [Todoist List Labels](block-integrations/todoist/labels.md#todoist-list-labels) | Gets all personal labels from Todoist |
| [Todoist List Projects](block-integrations/todoist/projects.md#todoist-list-projects) | Gets all projects and their details from Todoist |
| [Todoist List Sections](block-integrations/todoist/sections.md#todoist-list-sections) | Gets all sections and their details from Todoist |
| [Todoist Remove Shared Labels](block-integrations/todoist/labels.md#todoist-remove-shared-labels) | Removes all instances of a shared label |
| [Todoist Rename Shared Labels](block-integrations/todoist/labels.md#todoist-rename-shared-labels) | Renames all instances of a shared label |
| [Todoist Reopen Task](block-integrations/todoist/tasks.md#todoist-reopen-task) | Reopens a task in Todoist |
| [Todoist Update Comment](block-integrations/todoist/comments.md#todoist-update-comment) | Updates a Todoist comment |
| [Todoist Update Label](block-integrations/todoist/labels.md#todoist-update-label) | Updates a personal label in Todoist |
| [Todoist Update Project](block-integrations/todoist/projects.md#todoist-update-project) | Updates an existing project in Todoist |
| [Todoist Update Task](block-integrations/todoist/tasks.md#todoist-update-task) | Updates an existing task in Todoist |

## Logic and Control Flow

| Block Name | Description |
|------------|-------------|
| [Calculator](block-integrations/logic.md#calculator) | Performs a mathematical operation on two numbers |
| [Condition](block-integrations/logic.md#condition) | Handles conditional logic based on comparison operators |
| [Count Items](block-integrations/logic.md#count-items) | Counts the number of items in a collection |
| [Data Sampling](block-integrations/logic.md#data-sampling) | This block samples data from a given dataset using various sampling methods |
| [Exa Webset Ready Check](block-integrations/exa/websets.md#exa-webset-ready-check) | Check if webset is ready for next operation - enables conditional workflow branching |
| [If Input Matches](block-integrations/logic.md#if-input-matches) | Handles conditional logic based on comparison operators |
| [Parallel Choice Decision](block-integrations/parallel/choice.md#parallel-choice-decision) | Pick one of several options using current web evidence from Parallel, with a probability for each option |
| [Parallel Yes No Decision](block-integrations/parallel/yes_no.md#parallel-yes-no-decision) | Answer a yes/no question using current web evidence from Parallel, and forward data to the yes, no or unsure output |
| [Pinecone Init](block-integrations/logic.md#pinecone-init) | Initializes a Pinecone index |
| [Pinecone Insert](block-integrations/logic.md#pinecone-insert) | Upload data to a Pinecone index |
| [Pinecone Query](block-integrations/logic.md#pinecone-query) | Queries a Pinecone index |
| [Step Through Items](block-integrations/logic.md#step-through-items) | Iterates over a list or dictionary and outputs each item |

## Input/Output

| Block Name | Description |
|------------|-------------|
| [Exa Search Monitor Trigger](block-integrations/exa/search_monitor_trigger.md#exa-search-monitor-trigger) | Triggers when an Exa Search Monitor reports new results |
| [Exa Webset Webhook](block-integrations/exa/webhook_blocks.md#exa-webset-webhook) | Triggers when Exa reports a Websets event, such as a new item, a finished search, a completed export or a monitor run |
| [Generic Webhook Trigger](block-integrations/generic_webhook/triggers.md#generic-webhook-trigger) | This block will output the contents of the generic input for the webhook |
| [Read RSS Feed](block-integrations/misc.md#read-rss-feed) | Reads RSS feed entries from a given URL |
| [Send Authenticated Web Request](block-integrations/misc.md#send-authenticated-web-request) | Make an authenticated HTTP request with host-scoped credentials (JSON / form / multipart) |
| [Send Email](block-integrations/misc.md#send-email) | This block sends an email using the provided SMTP credentials |
| [Send Web Request](block-integrations/misc.md#send-web-request) | Make an HTTP request (JSON / form / multipart) |

## Agent Integration

| Block Name | Description |
|------------|-------------|
| [Agent Executor](block-integrations/misc.md#agent-executor) | Executes an existing agent inside your agent |
| [AutoPilot](block-integrations/misc.md#autopilot) | Execute tasks using AutoGPT AutoPilot with full access to platform tools (agent management, workspace files, web fetch, block execution, and more) |

## CRM Services

| Block Name | Description |
|------------|-------------|
| [Add Lead To Campaign](block-integrations/smartlead/campaign.md#add-lead-to-campaign) | Add a lead to a campaign in SmartLead |
| [CallRail Mark Call As Spam](block-integrations/callrail/call_updates.md#callrail-mark-call-as-spam) | Mark a CallRail call as spam |
| [CallRail Update Call](block-integrations/callrail/call_updates.md#callrail-update-call) | Add a note or tags to a CallRail call, or set its lead status or value |
| [Clover Create Customer](block-integrations/clover/customers.md#clover-create-customer) | Add a customer to Clover |
| [Clover Find Customers](block-integrations/clover/customers.md#clover-find-customers) | Find a Clover business's customers by name, email or phone, or list them all |
| [Company Enrichment](block-integrations/dataforb2b/enrich.md#company-enrichment) | Look up and enrich a company using DataForB2B's B2B database — firmographics, headcount/size, industry, domain and social profiles from a company domain, name or LinkedIn URL |
| [Company Search](block-integrations/dataforb2b/search.md#company-search) | Search companies and accounts by structured filters — industry, headcount/size, location, funding, keywords — using DataForB2B's database |
| [Create Campaign](block-integrations/smartlead/campaign.md#create-campaign) | Create a campaign in SmartLead |
| [Facebook Get New Leads](block-integrations/facebook/leads.md#facebook-get-new-leads) | Get the people who filled in a form on your Facebook lead ads since the last check: name, phone, email, every answer, and which form and ad they came from |
| [Housecall Pro Create Customer](block-integrations/housecall_pro/customers.md#housecall-pro-create-customer) | Add a customer to Housecall Pro, with a service address |
| [Housecall Pro Create Job](block-integrations/housecall_pro/jobs.md#housecall-pro-create-job) | Create a job in Housecall Pro for a customer and address that are already there |
| [Housecall Pro Create Lead](block-integrations/housecall_pro/leads.md#housecall-pro-create-lead) | Add a lead to Housecall Pro for a customer who is already there, for the office to follow up |
| [Housecall Pro Find Customers](block-integrations/housecall_pro/customers.md#housecall-pro-find-customers) | Find Housecall Pro customers by name, email, phone number or address, most recently added first |
| [Housecall Pro List Estimates](block-integrations/housecall_pro/estimates.md#housecall-pro-list-estimates) | List Housecall Pro estimates for a period, a customer or a status, with each option's price and whether it was approved |
| [Housecall Pro List Invoices](block-integrations/housecall_pro/invoices.md#housecall-pro-list-invoices) | List Housecall Pro invoices by status, customer or date, most recently created first, with the total and what is still owed on each |
| [Housecall Pro List Jobs](block-integrations/housecall_pro/jobs.md#housecall-pro-list-jobs) | List Housecall Pro jobs for a period, a customer or a status, with schedule, address, crew, total and what is still owed |
| [Housecall Pro Reschedule Job](block-integrations/housecall_pro/jobs.md#housecall-pro-reschedule-job) | Move a Housecall Pro job to a new time, or put an unscheduled one on the schedule |
| [Hub Spot Associate Deal](block-integrations/hubspot/deal.md#hub-spot-associate-deal) | Associates a HubSpot deal with a contact or a company |
| [Hub Spot Company](block-integrations/hubspot/company.md#hub-spot-company) | Manages HubSpot companies - create, update, and retrieve company information |
| [Hub Spot Contact](block-integrations/hubspot/contact.md#hub-spot-contact) | Manages HubSpot contacts - create, update, and retrieve contact information |
| [Hub Spot Deal](block-integrations/hubspot/deal.md#hub-spot-deal) | Creates or updates a HubSpot deal |
| [Hub Spot Deal Pipelines](block-integrations/hubspot/deal.md#hub-spot-deal-pipelines) | Lists the HubSpot deal pipelines and their stages |
| [Hub Spot Get Deal](block-integrations/hubspot/deal.md#hub-spot-get-deal) | Gets a HubSpot deal by ID, with its contacts and companies |
| [Hub Spot Search Deals](block-integrations/hubspot/deal.md#hub-spot-search-deals) | Searches HubSpot deals by text, pipeline, stage or any deal property; HubSpot's search trails writes by a few seconds, so a deal created or changed just before may not be found yet |
| [Jobber Create Client](block-integrations/jobber/clients.md#jobber-create-client) | Add a client to Jobber, with their service address as a property |
| [Jobber Create Property](block-integrations/jobber/clients.md#jobber-create-property) | Add a service address (property) to an existing Jobber client |
| [Jobber Create Request](block-integrations/jobber/work.md#jobber-create-request) | Open a service request in Jobber for the team to review |
| [Jobber List Client Invoices](block-integrations/jobber/work.md#jobber-list-client-invoices) | List a Jobber client's invoices, most recently created first, with status, due date and what is still owed on each: to answer billing questions or plan a reminder |
| [Jobber List Client Jobs](block-integrations/jobber/work.md#jobber-list-client-jobs) | List a Jobber client's jobs, newest first, with status, schedule and total: to answer 'when are you coming?' |
| [Jobber List Client Properties](block-integrations/jobber/clients.md#jobber-list-client-properties) | List a Jobber client's service addresses (properties), to pick the one a request or job is for |
| [Jobber Search Clients](block-integrations/jobber/clients.md#jobber-search-clients) | Find Jobber clients by name, email, phone or address, to see whether a caller is already a client before adding them |
| [People Search](block-integrations/dataforb2b/search.md#people-search) | Search people and B2B leads by structured filters — job title, company, location, industry, seniority, skills — using DataForB2B's database |
| [Profile Enrichment](block-integrations/dataforb2b/enrich.md#profile-enrichment) | Look up and enrich a professional profile from a LinkedIn URL using DataForB2B's B2B database — returns the full profile (current role, experience and skills) plus work email, personal email and GitHub |
| [Quick Books Find Customers](block-integrations/quickbooks/lookups.md#quick-books-find-customers) | Find QuickBooks Online customers by name or email, with the id the invoice and payment blocks need and what each one owes |
| [Quick Books Find Vendors](block-integrations/quickbooks/lookups.md#quick-books-find-vendors) | Find QuickBooks Online vendors (suppliers) by name or email, with the id Find QuickBooks Bills needs and what is owed to each |
| [Save Campaign Sequences](block-integrations/smartlead/campaign.md#save-campaign-sequences) | Save sequences within a campaign |
| [Square Create Customer](block-integrations/square/customers.md#square-create-customer) | Add a customer to Square |
| [Square Find Customers](block-integrations/square/customers.md#square-find-customers) | Find a Square business's customers by name, email or phone, or list them all |
| [Treg Enrich Company](block-integrations/treg/companies.md#treg-enrich-company) | Look up a company (what it does, size, industry, founding year, headquarters and LinkedIn) from its domain, name, LinkedIn page or an employee's email, through Treg |
| [Treg Enrich Person](block-integrations/treg/people.md#treg-enrich-person) | Look up a person (name, job title, company, LinkedIn and location) from an email, a LinkedIn URL, or a name and company domain, through Treg |
| [Treg Find Company Jobs](block-integrations/treg/companies.md#treg-find-company-jobs) | List a company's open job listings, a strong signal of what it is investing in, through Treg |
| [Treg Find LinkedIn From Email](block-integrations/treg/people.md#treg-find-linkedin-from-email) | Find the LinkedIn profile behind a work email, through Treg |
| [Treg Find Personal Email](block-integrations/treg/emails.md#treg-find-personal-email) | Find a person's personal email (Gmail, Outlook and so on) from their LinkedIn URL or work email, through Treg |
| [Treg Find Phone Number](block-integrations/treg/phone.md#treg-find-phone-number) | Find a person's phone number from their LinkedIn URL, email, or name and company domain |
| [Treg Find Similar Companies](block-integrations/treg/companies.md#treg-find-similar-companies) | Find companies similar to one you name, through Treg |
| [Treg Find Work Email](block-integrations/treg/emails.md#treg-find-work-email) | Find a person's work email from their name and company domain, or their LinkedIn URL |
| [Treg Search Companies](block-integrations/treg/companies.md#treg-search-companies) | Find companies by description, name, industry or the technology they use |
| [Treg Search People](block-integrations/treg/people.md#treg-search-people) | Find people by description, company, job title or name |
| [Treg Verify Email](block-integrations/treg/emails.md#treg-verify-email) | Check whether an email address accepts mail before you send to it, through Treg's cheapest available verifier |
| [Xero Find Contacts](block-integrations/xero/lookups.md#xero-find-contacts) | Find Xero contacts (customers and suppliers) by name or email, with the id the invoice, bill and payment blocks need and what each one owes or is owed |
| [Zendesk Get User](block-integrations/zendesk/users.md#zendesk-get-user) | Get a Zendesk user by id, such as the customer who asked for a ticket: name, email, role, organization and time zone |

## AI Safety

| Block Name | Description |
|------------|-------------|
| [Nvidia Deepfake Detect](block-integrations/nvidia/deepfake.md#nvidia-deepfake-detect) | Detects potential deepfakes in images using Nvidia's AI API |

## Issue Tracking

| Block Name | Description |
|------------|-------------|
| [Linear Create Comment](block-integrations/linear/comment.md#linear-create-comment) | Creates a new comment on a Linear issue |
| [Linear Create Issue](block-integrations/linear/issues.md#linear-create-issue) | Creates a new issue on Linear |
| [Linear Get Project Issues](block-integrations/linear/issues.md#linear-get-project-issues) | Gets issues from a Linear project filtered by status and assignee |
| [Linear Search Issues](block-integrations/linear/issues.md#linear-search-issues) | Searches for issues on Linear |
| [Linear Search Projects](block-integrations/linear/projects.md#linear-search-projects) | Searches for projects on Linear |

## Hardware

| Block Name | Description |
|------------|-------------|
| [Compass AI Trigger](block-integrations/compass/triggers.md#compass-ai-trigger) | This block will output the contents of the compass transcription |
| [RMFG Event Trigger](block-integrations/rmfg/triggers.md#rmfg-event-trigger) | Triggers when an RMFG design, quote, cart or order changes |
| [RMFG Get Image](block-integrations/rmfg/images.md#rmfg-get-image) | Downloads RMFG's rendered picture of a design or part, with holes and bends labelled |

## Marketing

| Block Name | Description |
|------------|-------------|
| [Google Business Profile Add Photo](block-integrations/google/business_profile_photos.md#google-business-profile-add-photo) | Adds a photo to a business's Google profile on Search and Maps, as its logo, cover, or a photo of the outside, inside, products, food, team and more |
| [Google Business Profile Create Post](block-integrations/google/business_profile_posts.md#google-business-profile-create-post) | Publishes a post on a business's Google profile, shown on Search and Maps: a news update, an event or an offer, with an optional photo and button such as Book or Order |
| [Google Business Profile Update Hours](block-integrations/google/business_profile_updates.md#google-business-profile-update-hours) | Changes the opening hours Google Search and Maps show for a business: the regular weekly hours, and special hours for holidays and other dates |
| [Google Business Profile Update Info](block-integrations/google/business_profile_updates.md#google-business-profile-update-info) | Changes what Google Search and Maps show about a business: its description, website, phone numbers, or whether it is open or temporarily closed |
