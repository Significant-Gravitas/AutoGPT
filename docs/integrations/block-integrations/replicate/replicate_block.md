---
description: Run any AI model hosted on the Replicate platform.
layout:
  description:
    visible: false
---

# Replicate Replicate Block
<!-- MANUAL: file_description -->
Blocks for running any AI model hosted on the Replicate platform.
<!-- END MANUAL -->

[Replicate on AutoGPT](https://agpt.co/integrations/replicate/)

## Replicate Model

### What it is
Run Replicate models synchronously. Files a model makes are saved to your Files and given in `files`, which lasts; a file link in `result` soon stops working.

### How it works
<!-- MANUAL: how_it_works -->
This block runs any model hosted on Replicate using their API. Specify the model name in owner/model format, provide inputs as a dictionary, and optionally pin to a specific version. Files you give in `files` go to the model's input named by `file_input_field`, in the shape the model's schema on Replicate gives that input: a list if it is an array, even for one file, and a single value if not. Several files for an input that takes one, or an input the model doesn't have, stop the block with a message before the model runs. If the schema can't be read, or gives the input no type, one file goes as a single value and several as a list, and only Replicate checks them.

The block waits for completion and returns the model output along with status information. Files the model makes are also saved to your Files and returned as `files`, because Replicate soon deletes its own copies. A file that can't be saved is left out of `files`.

A run of an official Replicate model is charged at that model's published price, for the quantity Replicate reports or, when it reports none, an estimate from the run's inputs (a language model's prompt length and output-token limit); a community model is charged by its run time. On the platform's Replicate key, a run the block can't price that way is refused before it starts: an official model Replicate bills by a quantity the block can't measure (such as image megapixels), an input the model bills in a way the block can't count (such as an image sent to a language model), or a language model with no default output-token limit, run without a positive one. A run on your own Replicate key is never refused for its price. A pinned version must belong to the named model.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| model_name | The Replicate model name (format: 'owner/model-name') | str | Yes |
| model_inputs | Dictionary of inputs to pass to the model. Values may be strings, integers, floats, or booleans — Replicate model schemas commonly require booleans (e.g. ``generate_audio``, ``safety_checker``) and floats (e.g. ``temperature``, ``guidance_scale``). | Dict[str, str \| int \| float \| bool] | No |
| files | Files (image, audio, video, etc.) to send to the model. Each file is uploaded to Replicate and passed to the model under the field named by ``file_input_field``. Pass file references (URLs, uploaded files) here instead of inlining base64 in ``model_inputs``. | List[str (file)] | No |
| file_input_field | Name of the model input field that receives the uploaded ``files``. Defaults to ``image``, the most common name. Check the model's schema on Replicate for the exact name (common alternatives: ``input_image``, ``img``, ``image_input``, ``audio``, ``video``, ``mask``). The files go as a list if the model's schema makes this field an array, and as one value if not. | str | No |
| version | Version hash of the model to run. Leave empty to run the latest version: official models run through Replicate's model endpoint, and community models run their latest published version. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| result | The output from the Replicate model. A file comes as a link that soon stops working; use `files` for the copy that lasts | str |
| files | The files the model made (images, videos, audio), saved to your Files so they last. A file that couldn't be saved is left out; `result` still has its link. Not given for a model that only answers with text | List[str (file)] |
| status | Status of the prediction | str |
| model_name | Name of the model used | str |

### Possible use case
<!-- MANUAL: use_case -->
**Model Flexibility**: Access thousands of open-source AI models from a single interface.

**Custom Models**: Run your own models deployed on Replicate in workflows.

**Specialized AI Tasks**: Use best-of-breed models for specific tasks like upscaling, segmentation, or captioning.
<!-- END MANUAL -->

---
