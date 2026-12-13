# ipad-embed-server

An iPadOS app that turns an iPad into a LAN text-embedding server. It runs a GGUF embedding model with
[llama.cpp](https://github.com/ggml-org/llama.cpp) on the GPU (Metal, all layers offloaded) and speaks the same HTTP API as
`llama-server --embedding --pooling last`, so existing clients only need the new host and port. It can also host a
reranker next to the embedder and answer `POST /v1/rerank` like `llama-server --reranking` (see [Reranker](#reranker)).

- llama.cpp: the official Apple `llama-<tag>-xcframework.zip`, pinned in [`LLAMA_CPP_VERSION`](LLAMA_CPP_VERSION)
  (tag **b12864**, SHA-256 checked in CI).
- Default model: [`Qwen3-Embedding-4B-Q8_0.gguf`](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF), context 1024
  (configurable). Optional reranker, default
  [`Qwen3-Reranker-4B-Q4_K_M.gguf`](https://huggingface.co/gorse-io/Qwen3-Reranker-4B-GGUF) (2.50 GB), context 2048.
- Target: iPad with Apple silicon, iPadOS 17+ (built for an iPad Pro M5 with 12 GB).
- Two IPAs per release: `EmbedServer.ipa` (increased-memory-limit, use this one) and `EmbedServer-eva.ipa`
  (increased-memory-limit + extended-virtual-addressing). See [Getting more RAM](#getting-more-ram).

## API

Default port **5006** (changeable in the app). The server listens on all interfaces and advertises itself over Bonjour
as `embed-server` (`_http._tcp`).

| Method | Path | Notes |
| --- | --- | --- |
| `POST` | `/v1/embeddings` (alias `/embeddings`) | OpenAI format. `input`: string, array of strings, array of token ids, or array of token-id arrays. Optional `encoding_format`: `float` (default) or `base64`. |
| `POST` | `/embedding` | llama-server native format; accepts `input` or `content`. |
| `POST` | `/v1/rerank` (aliases `/rerank`, `/v1/reranking`, `/reranking`) | llama-server `--reranking` format, see [Reranker](#reranker). HTTP 501 `not_supported_error` if no reranker is loaded, 503 while it loads. |
| `GET` | `/health` | `{"status":"ok",...}` once the embedder is loaded (as in v0.2); HTTP 503 `{"error":{"code":503,"message":"Loading model","type":"unavailable_error"},...}` while it is not. Both also carry `memory` (the `/memory` numbers below plus the effective entitlements), `models` (`embedder` and `reranker`: `model`, `model_state`, `ready`, `backend`, `file_bytes`, `footprint_delta_bytes`), and the embedder's `model_state` and `backend` (`metal` or `cpu`, see [Always-on behaviour](#always-on-behaviour)). A rerank-only client should check `models.reranker.ready` (the reranker can be ready while the status is 503). |
| `GET` | `/memory` | Memory telemetry, see [Memory](#memory). |
| `GET` | `/v1/models` | The embedder (GGUF file name plus `n_embd`, `n_ctx`, `pooling: last`) first, then the reranker (`pooling: rank`) if one is loaded. |

```sh
curl http://IPAD_IP:5006/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input": ["first text", "second text"]}'
# {"model":"Qwen3-Embedding-4B-Q8_0.gguf","object":"list","usage":{"prompt_tokens":6,"total_tokens":6},
#  "data":[{"embedding":[...],"index":0,"object":"embedding"},{"embedding":[...],"index":1,"object":"embedding"}]}

curl http://IPAD_IP:5006/embedding -d '{"content": "hello"}'
# [{"index":0,"embedding":[[...]]}]
```

Behaviour matches llama-server's embedding path:

- Tokenisation with special tokens added and parsed (`add_special = true`, `parse_special = true`), so BOS/EOS follow
  the GGUF's settings.
- Last-token pooling (`LLAMA_POOLING_TYPE_LAST`) and Euclidean L2 normalisation, a port of
  `common_embd_normalize(..., embd_normalize = 2)`, the llama-server default.
- `"content"` in the body switches `/v1/embeddings` to the native response shape, as llama-server does.
- Error bodies use llama-server's `{"error":{"code","message","type"}}` shape.

Arrays are batched: short inputs are packed into one decode on separate sequences (up to 8 sequences and `n_ctx`
tokens per batch, since the sequences share one KV cache of `n_ctx` cells). Inputs longer than `n_ctx` (default 1024)
are rejected with HTTP 400, so set `n_ctx` to the longest chunk your client sends. All inference runs on a single serial
queue, one batch at a time.

**The model must be the same one the client's index was built with** (same GGUF, same quantisation). Embeddings from a
different model or quant are not comparable with the stored vectors, and the client must re-index if you change it.

## Reranker

A second model slot holds a reranker. It is loaded next to the embedder (both mmap'd, both on Metal, each with its own
inference queue so a rerank does not wait behind an embedding batch), switches to the CPU in the background like the
embedder, and stays loaded across launches. Nothing is downloaded until you ask: in *Settings → Reranker* the URL field
is pre-filled with the default, tap *Download & load* (2.50 GB). *Unload* frees it again.

Default: [`gorse-io/Qwen3-Reranker-4B-GGUF`](https://huggingface.co/gorse-io/Qwen3-Reranker-4B-GGUF),
`Qwen3-Reranker-4B-Q4_K_M.gguf`, 2,496,717,472 bytes (until v0.3.0 the default was the Q8_0, 4.28 GB; see
[GPU working set](#gpu-working-set) for why it was replaced). With stock llama-server b12864 the Q4_K_M and the
Q8_0 rank the self-test example below the same (0.9999 / 0.00004 / 0.00001). Qwen publishes no reranker GGUF; this conversion carries what
llama.cpp's converter writes for Qwen3-Reranker (`qwen3.pooling_type = 4` (RANK), `cls.output` = the "yes"/"no" rows of
the LM head, `tokenizer.chat_template.rerank`). Conversions made before llama.cpp supported the model (for example
`mradermacher/Qwen3-Reranker-4B-GGUF`) lack all three and would return meaningless scores, so the app refuses a GGUF
without RANK pooling in its metadata. BERT-style rerankers with RANK pooling (bge-reranker, jina-reranker) also work.

```sh
curl http://IPAD_IP:5006/v1/rerank -H 'Content-Type: application/json' \
  -d '{"query": "What is the capital of France?", "documents": ["Paris is the capital of France.", "Bananas are yellow."], "top_n": 2}'
# {"model":"Qwen3-Reranker-4B-Q4_K_M.gguf","object":"list","usage":{"prompt_tokens":...,"total_tokens":...},
#  "results":[{"index":0,"relevance_score":0.99...},{"index":1,"relevance_score":0.00...}]}
```

Behaviour matches llama-server `--reranking` (llama.cpp b12864, ported from `tools/server`):

- Request: `query` and `documents` (Jina format), each a string or `{"text": string | [string]}`; optional `top_n`
  (default: all documents, negative is HTTP 400) and `model` (echoed). With `texts` instead of `documents` (TEI format)
  the response is a bare array of `{"index","score"}`, plus `"text"` with `"return_text": true`. Images are refused
  (llama-server needs `--mmproj` for them).
- Prompt (`format_prompt_rerank`): the GGUF's `tokenizer.chat_template.rerank` with `{query}` and `{document}`
  replaced in one pass, tokenised with `add_special = false`, `parse_special = true`. For Qwen3-Reranker that template is
  the system prompt "Judge whether the Document meets the requirements based on the Query and the Instruct provided...",
  the instruct "Given a web search query, retrieve relevant passages that answer the query", then
  `<Query>: {query}` / `<Document>: {document}` and an empty `<think>` block. GGUFs without a rerank template use
  `[BOS] query [EOS] [SEP] document [EOS]`.
- Score (`LLAMA_POOLING_TYPE_RANK`, `send_rerank`): the last token's hidden state times `cls.output`, softmax for
  Qwen3, and the first value is the score, so `relevance_score` is P("yes") in [0, 1]. Results are sorted by score,
  highest first (ties in input order), and cut to `top_n`.
- Self-test: after every reranker load the app scores a fixed example (query "Where did Vaelen hide the iron seal?",
  documents "Vaelen buried the iron seal under the chapel altar.", "Orin is owed 50 gold.", "The weather turned cold
  in the mountains."). Unless document 0 scores at least 0.1 above both others, the model is unloaded and the slot is
  failed with the scores in `/health` `models.reranker.model_state` (and `self_test`, `self_test_scores` in `/memory`),
  so a GGUF with a broken rank head never serves flat scores.
- One prompt per document, batched like embeddings (up to 8 per decode). A prompt longer than the reranker's `n_ctx`
  (default 2048, separate from the embedder's) is HTTP 400; raise it in Settings if your documents are long.

Memory for the default pair on the M5 iPad (limit 12.00 GiB, 11.76 GiB available before loading anything): 4.28 GB
(3.99 GiB) + 2.50 GB (2.33 GiB) = 6.31 GiB of weights, plus about 0.4 GiB of KV caches (Qwen3-4B: 144 MiB per 1024
tokens, so 144 MiB for the embedder at 1024 and 288 MiB for the reranker at 2048) and about 0.45 GiB of compute
buffers. The memory check needs 6.31 + 1 GiB margin = 7.31 GiB, so the pair fits even if the weights count in full
against the footprint. The measured `footprint_delta_bytes` of each model is on screen and in `/memory` (`models`).

### GPU working set

Every Metal buffer of both slots (the no-copy buffers over the mmap'd weights, KV caches, compute buffers) counts
against the GPU working set, `recommendedMaxWorkingSetSize` = 8.00 GiB (8,589,950,976 bytes) on the 12 GB M5 iPad.
v0.3.0's default pair (two Q8_0 files) reached 8.31 GiB (`current_allocated_bytes` 8,922,644,480). Past the working
set, Metal command buffers fail. ggml-metal only notices the failure when it waits for the outputs, so the first
failing decode still returns success with zeroed outputs (every rerank score exactly 0.5, softmax of two zero logits)
and every later one fails with -3 until the context is recreated. So after each load the app compares Metal's
`currentAllocatedSize` with the working set and refuses the model if it is over (`/memory`:
`metal_allocated_after_bytes`, `metal_working_set_bytes`; *Skip memory check* skips this too). The default pair is
about 6.7 GiB (the measured 8.31 GiB minus the 1.66 GiB smaller reranker file). To use a bigger reranker, shrink the embedder or the contexts first.

## Model management

Models live in the app's **Documents** folder, which is visible in the Files app (*On My iPad → Embed Server*, enabled
by `UIFileSharingEnabled` and `LSSupportsOpeningDocumentsInPlace`). You can copy any `.gguf` there from Files, a USB
drive or a Mac/PC (Finder/iTunes file sharing). The settings panel (tap *Settings*) has:

An **Embedder** and a **Reranker** section, each with:

- **Model** picker: every `.gguf` in Documents with its size; picking one loads it into that slot. *Rescan* refreshes
  the list. The reranker section also has *Unload*.
- **URL** field + *Download & load*: downloads a Hugging Face `.../resolve/main/<file>.gguf` link into Documents with a
  progress bar, then loads it. *Re-download* fetches the URL again. The slot's current model keeps serving meanwhile.
- **n_ctx** (64-32768, default 1024 for the embedder, 2048 for the reranker) and **n_ubatch** (32-8192, default 512).

Then **Port** + *Apply* (also reloads a slot whose n_ctx/n_ubatch changed), and:
- **Keep running in background** and **Skip memory check** toggles (below).

On first launch the default embedding model (about 4.3 GB) downloads automatically; the reranker only when you tap
*Download & load* in its section. Files from v0.1.0 (Application Support) are
moved to Documents on first start. Models are no longer deleted automatically; delete unused ones in the Files app.
To try the 8B model, download
`https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF/resolve/main/Qwen3-Embedding-8B-Q6_K.gguf` (6.21 GB) and compare
with `/memory`. It produces different vectors, so the client must re-index if you switch for real.

**Memory check before loading.** The app refuses to load a GGUF larger than `os_proc_available_memory()` minus 1 GiB and
says so on screen, in `/health` (`model_state`) and in `/memory`. That is deliberately conservative: XNU leaves clean
file-backed pages (the mmap'd weights) out of `phys_footprint`, but it does count `iokit_mapped` memory, and whether
Metal's no-copy buffer over the mapping lands there could not be settled from the source. If `/memory` shows a
`footprint_delta_bytes` far below the file size after loading a model, the weights are not counted and you can enable
*Skip memory check* to try a bigger file. If the app is killed during a load, the next launch does not retry that slot
automatically (it shows "the previous load ... did not finish"); pick a model to try again.

With both slots in use the check covers both models: the two loads run one after the other, and the second needs
new file + other file + 1 GiB <= `os_proc_available_memory()` + the footprint the other model's load added. If the
weights count in the footprint, that is the single-file check again (available already excludes the other model); if
they do not, both files must fit in what is left. A refusal names both files and sizes.

## Always-on behaviour

While the app is in the foreground it disables Auto-Lock, shows a black screen at low brightness (the *Dim screen* toggle
sets 5% or 50%) with `IP:port`, then for the embedder and the reranker the model, state, load summary (footprint),
backend, request count and last latency, then memory and entitlements. Without keep-alive iOS
stops network listeners when an app goes to the background, so the listener restarts each time the app returns to
the foreground.

**Keep running in background** (default off) starts a silent `AVAudioSession` `.playback` loop (mixes with other audio;
Info.plist `UIBackgroundModes = audio`), so iOS does not suspend the app and the listener keeps answering while you use
other apps. It costs battery because the audio hardware stays awake (minor on the charger). It does not protect the app
from being killed when the system as a whole runs out of memory: a background app with a multi-GB footprint is among the
first to go. Another app taking exclusive audio interrupts it; the loop restarts when the interruption ends. Guided
Access (below) is still the most reliable setup.

**Screen off** (Settings, default on; timeout 10/20/60 s, default 20 s) protects OLED panels (iPad Pro M4/M5 tandem OLED)
from burn-in: after the timeout without touch the whole view becomes pure black (#000, no text, status bar and home
indicator hidden) and brightness drops to the minimum. OLED pixels at #000 are off. Any tap shows the stats again for
the timeout and restores the brightness (it is also restored when you leave the app). While the stats are visible the
text block shifts by a few points every 60 s (pixel shift). Auto-Lock stays disabled, so the listener keeps running
while the screen is black.

With **Keep running in background** on you may instead lock the iPad (top button): the audio loop keeps the app alive
and the listener keeps answering, but on the CPU. iOS refuses GPU work from background apps (the Metal command buffer
fails with `BackgroundExecutionNotPermitted`, which llama.cpp reported as `llama_process failed with code -3`), so:

| Setup | Backend | Speed |
| --- | --- | --- |
| App in the foreground, **Screen off** (black screen, Auto-Lock disabled) | `metal` (GPU) | fastest, **recommended** |
| iPad locked or another app in front, with **Keep running in background** | `cpu` (one thread per performance core) | slower (not measured yet) |

On `UIApplication.didEnterBackground` the app switches to a CPU llama context over the same mmap'd GGUF (no GPU
layers, no weight repacking, so the weights are not copied); on `willEnterForeground` it switches back to a fresh Metal
context. Requests that arrive during a switch wait for it instead of failing. If the CPU context cannot be created,
embedding requests get HTTP 503 `unavailable_error` with the reason. The reranker slot switches the same way (rerank
requests too). The current backend of each model is on screen (*backend* line under it),
in `/health` (`backend`: `metal` or `cpu`) and in `/memory` (`backend`, `backend_info`).

Info.plist has `NSLocalNetworkUsageDescription` and `NSBonjourServices = [_http._tcp]`. On first launch, accept the
*Local Network* prompt.

## Memory

`GET /memory` (and the *memory* / *entitlements* rows on screen) report what the kernel says, so limits are measured, not
assumed:

| Field | Meaning |
| --- | --- |
| `now.os_proc_available_memory_bytes` | Bytes left before jetsam kills the app (limit minus footprint). |
| `now.phys_footprint_bytes` | `TASK_VM_INFO` `phys_footprint`, the value jetsam compares with the limit. |
| `now.limit_bytes` | footprint + available, i.e. the app's actual memory limit. |
| `now.external_bytes` | Resident file-backed pages. mmap'd weights show up here, outside the footprint. |
| `phys_footprint_peak_since_launch_bytes` | Kernel lifetime peak (`ledger_phys_footprint_peak`). |
| `physical_memory_bytes` | Device RAM. |
| `entitlements` | `effective` (runtime check via `SecTaskCopyValueForEntitlement`, falling back to the code signature), plus `runtime`, `code_signature` and `provisioning_profile` (from `embedded.mobileprovision`) separately. |
| `kernel_sysctl` | `kern.max_task_pmem`, `kern.entitled_max_task_pmem`, `kern.memorystatus_swap_all_apps` if the sandbox allows reading them (else `null`). |
| `model` | Load parameters (`n_ctx`, `n_ubatch`, `flash_attn`, `load_mode`, `causal_attn`), `memory_check`, `footprint_before/after/delta_bytes`, and llama.cpp's own buffer-size log lines. |
| `backend`, `backend_info` | `metal` or `cpu` (`none` before a model is loaded), the requested backend, the last switch error, the number of switches and the CPU thread count. |
| `reranker` | `model`, `model_state`, `backend`, `backend_info` as above for the reranker slot (`model` also has `n_cls_out` and `rerank_template`). `model`, `model_state` and `backend` at the top level stay the embedder's. |
| `models` | Per slot (`embedder`, `reranker`): file name, state, backend, `file_bytes`, `footprint_delta_bytes`; plus `total_file_bytes` and `total_footprint_delta_bytes`. |
| `events` | Snapshots at launch, before/after each load, after every batch, on errors and on backgrounding. They are also logged to os_log (subsystem `io.github.gavendor98.embedserver`, category `memory`). |

```sh
curl -s http://IPAD_IP:5006/memory | python3 -m json.tool | less
```

How the footprint is kept small (llama.cpp b12864, checked in its source; the sizes are estimates until measured):

- **Weights: mmap, never in the heap.** `load_mode = LLAMA_LOAD_MODE_MMAP` maps the GGUF `PROT_READ`, `MAP_SHARED`;
  Metal wraps the mapping with `newBufferWithBytesNoCopy`, so weights are clean file-backed pages. All layers are on
  Metal (`n_gpu_layers = -1`).
- **KV cache: `n_ctx`.** One cache of `n_ctx` cells shared by the 8 sequences. For Qwen3-Embedding-4B and 8B (36 layers,
  8 KV heads x 128, f16) that is about 144 MiB per 1024 tokens: 144 MiB at the default 1024, 1.1 GiB at v0.1.0's 8192.
- **Compute buffer: `n_ubatch`.** Activations scale with `n_ubatch` (and, without flash attention, attention scores scale
  with `n_ubatch x n_ctx`). Qwen3-Embedding is causal (its GGUF has no `attention.causal` key, so llama.cpp defaults to
  causal), and for causal models llama.cpp splits a sequence across ubatches, so `n_ubatch` can be smaller than the
  input. Only non-causal (BERT-style) models need `n_ubatch >= tokens per sequence`; for those the app automatically
  raises `n_ubatch` to `n_ctx`. Smaller `n_ubatch` = smaller buffer but more GPU passes per batch (slower); 512 is the
  default, try 128-256 if memory is tight.
- **Flash attention: auto.** `LLAMA_FLASH_ATTN_TYPE_AUTO` makes llama.cpp test the Metal kernel and fall back if it is
  missing; the outcome is in `model.flash_attn` (`on` / `off (not supported)`).

## Getting more RAM

Status (2026-11): there is no public jailbreak or TrollStore for M5 iPads on iPadOS 26, so a signed entitlement is the
only way to raise the limit.

What the entitlements do (XNU source, `kern_memorystatus.c` / `kern_exec.c`):

- `com.apple.developer.kernel.increased-memory-limit` raises the per-app jetsam limit to the device's
  `entitled_max_task_pmem`. On devices with app swap enabled (`memorystatus_swap_all_apps`, M-series iPads) that value is
  the full DRAM size. It also gives the app the large ("jumbo") virtual address space.
- `com.apple.developer.kernel.extended-virtual-addressing` only gives the large address space, which the first one
  already does. So `EmbedServer.ipa` (increased-memory-limit only) is enough; `EmbedServer-eva.ipa` is just for testing.
- AltStore and SideStore sign with the entitlements that are both in the IPA and in the provisioning profile Apple
  generates for the App ID. An entitlement the App ID lacks is dropped rather than failing the install. AltStore's
  signing code cannot add the Increased Memory Limit capability to an App ID by itself, so with a free Apple ID you
  enable it once with [GetMoreRam](https://github.com/hugeBlack/GetMoreRam).

### AltStore 2.2+ (AltServer on the PC)

1. Install `EmbedServer.ipa` with AltStore (see [Sideloading](#sideloading-with-a-free-apple-id-altstore--altserver-on-windows)).
2. Download `GetMoreRam.ipa` from <https://github.com/hugeBlack/GetMoreRam/releases> and install it with AltStore too
   (*My Apps → +*). Free accounts allow 3 apps including AltStore, so this uses the last slot.
3. Open GetMoreRam → *Settings* → sign in with the **same Apple ID** AltStore uses.
4. *App IDs* → *Refresh* → tap the Embed Server App ID (AltStore registers it as
   `io.github.gavendor98.embedserver.<TEAMID>`) → *Add Increased Memory Limit*.
5. Back in AltStore, install `EmbedServer.ipa` again (*My Apps → +*). It installs over the old copy (Documents and the
   model stay) with a new profile that contains the entitlement. Later 7-day refreshes keep it, because the capability
   stays on the App ID. You can remove GetMoreRam afterwards to free the slot.
6. Check `/memory` (below).

### SideStore + GetMoreRam

1. Install `EmbedServer.ipa` and `GetMoreRam.ipa` with SideStore.
2. GetMoreRam → *Settings* → sign in with the Apple ID SideStore uses → *App IDs* → *Refresh* → tap Embed Server →
   *Add Increased Memory Limit*.
3. In SideStore install `EmbedServer.ipa` again (or refresh it) so it fetches the new profile.
4. Check `/memory`.

### Confirming it worked

```sh
curl -s http://IPAD_IP:5006/memory | python3 -c 'import json,sys; m=json.load(sys.stdin); n=m["now"]; \
  print(m["entitlements"]["effective"], "limit %.2f GiB" % (n["limit_bytes"]/2**30), "RAM %.2f GiB" % (n["physical_memory_bytes"]/2**30))'
```

- `entitlements.effective.increased-memory-limit` must be `true`, and `provisioning_profile` should show it too. If the
  profile says `false`, the App ID does not have the capability yet (repeat the GetMoreRam step, then reinstall).
- `now.limit_bytes` (footprint + available) is the real limit. Expected on a 12 GB M5 iPad Pro:
  - entitlement **not** active: the default limit, reported around 5-6 GiB (from third-party reports, not measured
    here). Note the value so you can compare.
  - entitlement active: clearly higher. Per XNU with app swap on, up to the full RAM (about 11-12 GiB); devices
    without app swap use a device-tree value, reported around 9-9.6 GiB. Anything well above the non-entitled number
    means it took effect.
- `kernel_sysctl` may give the exact limits (`kern.max_task_pmem_mb`, `kern.entitled_max_task_pmem_mb`) if readable.

## Building

There is no checked-in `.xcodeproj`. GitHub Actions ([`.github/workflows/build.yml`](.github/workflows/build.yml)) runs on
`macos-latest` with the latest stable Xcode. It:

1. downloads the pinned llama.cpp xcframework and checks its SHA-256,
2. runs `xcodegen generate` from [`project.yml`](project.yml),
3. builds `generic/platform=iOS` with `CODE_SIGNING_ALLOWED=NO`,
4. ad-hoc signs the app twice, once per entitlements file, only to embed the entitlements, and zips
   `EmbedServer.ipa` ([`EmbedServer.entitlements`](EmbedServer/EmbedServer.entitlements): increased-memory-limit) and
   `EmbedServer-eva.ipa` ([`EmbedServer-eva.entitlements`](EmbedServer/EmbedServer-eva.entitlements): plus
   extended-virtual-addressing); the log prints each IPA's entitlements,
5. uploads both IPAs as a workflow artifact. On `v*` tags it also attaches them to a GitHub Release.

To bump llama.cpp, edit `LLAMA_CPP_VERSION` (tag + SHA-256 of `llama-<tag>-xcframework.zip`).

## Sideloading with a free Apple ID (AltStore + AltServer on Windows)

1. On the Windows PC install **iTunes** and **iCloud** from Apple's website (not the Microsoft Store versions), then
   **AltServer** from <https://altstore.io>.
2. Connect the iPad by USB, unlock it, choose *Trust This Computer*. In iTunes, enable *Sync with this iPad over Wi-Fi*
   and click *Apply*.
3. Click the AltServer tray icon, choose *Install AltStore → your iPad*, and sign in with your Apple ID (a free one
   works). Use a secondary Apple ID if you prefer.
4. On the iPad: *Settings → General → VPN & Device Management* → trust your Apple ID. On iPadOS 16+ also turn on
   *Settings → Privacy & Security → Developer Mode* and restart.
5. Download `EmbedServer.ipa` (not `-eva`) from the latest [Release](../../releases) on the iPad, or copy it over. Then in AltStore:
   *My Apps → +* → pick the IPA. AltStore re-signs it with your Apple ID.
6. **Refresh every 7 days.** Free-account signatures expire after 7 days. Leave AltServer running on the PC on the same
   Wi-Fi with iTunes Wi-Fi sync on. AltStore refreshes in the background, or you can open AltStore and tap *Refresh All*.
   If it expires the app will not launch until refreshed. Your downloaded model stays.

Free Apple IDs are limited to 3 sideloaded apps (AltStore counts as one) and 10 App IDs per 7 days. If the App ID does
not have a memory entitlement, AltStore drops it and the app still installs, but with the default limit. Follow
[Getting more RAM](#getting-more-ram), or use a smaller quant (e.g. Q4_K_M).

## Recommended iPad settings

- *Settings → Display & Brightness → Auto-Lock → Never* (the app also disables the idle timer while open).
- *Settings → Battery → Charging → 80% limit* (or *Optimized*), since it will stay on the charger.
- **Guided Access** (*Settings → Accessibility → Guided Access*): turn on, open Embed Server, triple-click the top button
  → *Start*. This pins the app in the foreground so the server is not stopped.
- Give the iPad a DHCP reservation on your router so the IP stays fixed for clients.
- Low Power Mode off. Keep the iPad on Wi-Fi (not "Private Wi-Fi Address" rotating, or set it to *Fixed*).

## License

MIT
