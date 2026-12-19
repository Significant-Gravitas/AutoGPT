---
description: Ask Otto or an expert to find and run a model in chat.
layout:
  description:
    visible: false
---

# Model Catalog Blocks
<!-- MANUAL: file_description -->
Ask Otto or an expert to find and run a model in chat. Both catalogs support platform credits when the price can be calculated in advance. You can also connect your own provider key, in which case the provider bills your account directly.

If `status` reports an unconfirmed submission, avoid submitting again. The provider may already have started the job. For platform credits, the quote stays reserved while support checks the request ID. If you used your own key, check the job history in your provider account. If chat could not save the provider ID, you may need to retrieve the result there.

If you host the platform, set `PLATFORM_BASE_URL` to its public HTTPS address and allow incoming provider webhooks under `/api/integrations/model-catalog/webhooks/`. For platform credit runs, a signed callback can recover the provider request ID if the original response is lost. Without HTTPS, the platform can still poll saved requests, but an unconfirmed submission needs manual reconciliation.

If an output cannot be saved, check the available space in your workspace and use `status` again. For runs paid with platform credits, the catalog retries delivery for up to 24 hours after detecting completion. Billing can finish while delivery is still pending.
<!-- END MANUAL -->

## Fal Model Catalog

### What it is
Discover and run Fal models in chat for images, video, audio, speech, music, transcription, 3D and more. Search by task, describe a model, prepare validated inputs for a credit quote, run once, then use status to retrieve saved files and data.

### How it works
<!-- MANUAL: how_it_works -->
**Before requesting a Fal quote with platform credits**, check that you want to share the inputs with Fal. The `prepare` step sends your prompt, settings and the contents of selected workspace files to Fal for pricing, even if you never start generation. Replicate quotes use public pricing and compute the cost locally. Preparing with a personal Fal key skips the pricing request.

Use `search` with a task such as `image to video`, then `describe` with the returned `model_id` to see the supported inputs and outputs. Pass the model ID and your chosen settings to `prepare`. For a credit quote, Fal must return a complete, exact account estimate for those inputs. Changing settings such as duration or resolution requires a new quote.

The quote lasts 10 minutes. Use `run` once with its `request_id`, then use `status` with that same ID in the same chat. The quoted credits are reserved when the run starts. A lower confirmed charge returns the difference.

Fal can charge for a failed run. The catalog allows 15 minutes for delayed charges after it detects a success or failure. If Fal then confirms there are no billing events, a failed run gets a full refund and a successful run keeps the quoted charge. If the billing service is unavailable or its response is incomplete, the catalog keeps checking and the credits stay reserved.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| action | Search by task, describe one model, prepare and quote inputs, run once, then check status. | "search" \| "describe" \| "prepare" \| "run" \| "status" | Yes |
| query | Search keywords such as image editing, speech to text or music. | str | No |
| model_id | Exact model ID from search. Only for describe or prepare. | str | No |
| inputs | For prepare only. Match the described schema. Use workspace:// file references for media. | Dict[str, Any] | No |
| request_id | For run or status only. Copy the request ID from prepare exactly. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| result | Search results, model schema, credit quote, or job status with text, files, structured data and credits charged. | Dict[str, Any] |

### Possible use case
<!-- MANUAL: use_case -->
**Video budgeting** — Compare quotes for two clip lengths before generating a video.

**Voiceover** — Find a speech model and check which voices it supports.

**Image editing** — Supply a workspace image to a model that accepts a source image.
<!-- END MANUAL -->

---

## Replicate Model Catalog

### What it is
Discover and run Replicate models in chat for images, video, audio, speech, music, transcription, 3D and more. Search by task, describe a model, prepare validated inputs for a credit quote, run once, then use status to retrieve saved files and data.

### How it works
<!-- MANUAL: how_it_works -->
Use `search` to find a public model, then `describe` to check its input names, types and defaults. Use `prepare` with the selected `model_id` and `inputs`. The catalog calculates a credit quote from Replicate’s published rates when the billable quantity is known. If the price depends on unpredictable runtime, choose another model or connect your own key.

Use `run` with the prepared `request_id` within 10 minutes. If the job is still running, use `status` in the same chat to retrieve the result without starting another job. The result can contain workspace files, text and structured data.

For platform credit runs, a prediction canceled after it starts costs the full quote. A failed prediction or one aborted before it starts gets a full credit refund.

For models priced by output duration, use your own key when supplying video, audio or a file the catalog cannot identify as an image. The input media can determine the output length even if you request a shorter duration. For runs paid with platform credits, the catalog saves completed files to the original workspace even if you close the chat.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| action | Search by task, describe one model, prepare and quote inputs, run once, then check status. | "search" \| "describe" \| "prepare" \| "run" \| "status" | Yes |
| query | Search keywords such as image editing, speech to text or music. | str | No |
| model_id | Exact model ID from search. Only for describe or prepare. | str | No |
| inputs | For prepare only. Match the described schema. Use workspace:// file references for media. | Dict[str, Any] | No |
| request_id | For run or status only. Copy the request ID from prepare exactly. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| result | Search results, model schema, credit quote, or job status with text, files, structured data and credits charged. | Dict[str, Any] |

### Possible use case
<!-- MANUAL: use_case -->
**Image variations** — Check the cost of generating several images from one prompt.

**Transcription** — Find a model that accepts an audio file and returns text.

**Upscaling** — Check which scale factors a model supports before submitting a photo.
<!-- END MANUAL -->

---
