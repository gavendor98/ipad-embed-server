# ipad-embed-server

An iPadOS app that turns an iPad into a LAN text-embedding server. It runs a GGUF embedding model with
[llama.cpp](https://github.com/ggml-org/llama.cpp) on the GPU (Metal, all layers offloaded) and speaks the same HTTP API as
`llama-server --embedding --pooling last`, so existing clients only need the new host and port.

- llama.cpp: the official Apple `llama-<tag>-xcframework.zip`, pinned in [`LLAMA_CPP_VERSION`](LLAMA_CPP_VERSION)
  (tag **b12864**, SHA-256 checked in CI).
- Default model: [`Qwen3-Embedding-4B-Q8_0.gguf`](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF), context 8192.
- Target: iPad with Apple silicon, iPadOS 17+ (built for an iPad Pro M5 with 12 GB).

## API

Default port **5006** (changeable in the app). The server listens on all interfaces and advertises itself over Bonjour
as `embed-server` (`_http._tcp`).

| Method | Path | Notes |
| --- | --- | --- |
| `POST` | `/v1/embeddings` (alias `/embeddings`) | OpenAI format. `input`: string, array of strings, array of token ids, or array of token-id arrays. Optional `encoding_format`: `float` (default) or `base64`. |
| `POST` | `/embedding` | llama-server native format; accepts `input` or `content`. |
| `GET` | `/health` | `{"status":"ok"}` once the model is loaded; HTTP 503 `{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}` while downloading/loading. |
| `GET` | `/v1/models` | One entry: the GGUF file name plus `n_embd`, `n_ctx`. |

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

Arrays are batched: short inputs are packed into one decode on separate sequences (up to 8 sequences, 2048 tokens per
batch). An input longer than the batch is processed alone in chunks. Inputs longer than the 8192-token context are
rejected with HTTP 400. All inference runs on a single serial queue, one batch at a time.

**The model must be the same one the client's index was built with** (same GGUF, same quantisation). Embeddings from a
different model or quant are not comparable with the stored vectors, and the client must re-index if you change it.

## Model management

The settings panel (tap *Settings*) has a Hugging Face GGUF URL field (a `.../resolve/main/<file>.gguf` link) and the
port. *Apply* downloads the file into the app's Application Support folder, with a progress bar, then reloads the model.
After a successful load, older `.gguf` files are deleted to free space. *Re-download* fetches the current URL again.
On first launch the default model (about 4.3 GB) downloads automatically.

## Always-on behaviour

While the app is in the foreground it disables Auto-Lock, shows a black screen at low brightness (the *Dim screen* toggle
sets 5% or 50%) with `IP:port`, model, request count and last latency. iOS stops network listeners when an app goes to
the background, so the listener restarts each time the app returns to the foreground. **Keep the app in the foreground.**

Entitlements requested: `com.apple.developer.kernel.increased-memory-limit` and
`com.apple.developer.kernel.extended-virtual-addressing`, so the 4B Q8 model (about 4.3 GB) plus context fits.
Info.plist has `NSLocalNetworkUsageDescription` and `NSBonjourServices = [_http._tcp]`. On first launch, accept the
*Local Network* prompt.

## Building

There is no checked-in `.xcodeproj`. GitHub Actions ([`.github/workflows/build.yml`](.github/workflows/build.yml)) runs on
`macos-latest` with the latest stable Xcode. It:

1. downloads the pinned llama.cpp xcframework and checks its SHA-256,
2. runs `xcodegen generate` from [`project.yml`](project.yml),
3. builds `generic/platform=iOS` with `CODE_SIGNING_ALLOWED=NO`,
4. ad-hoc signs the app only to embed the entitlements, then zips `Payload/EmbedServer.app` into `EmbedServer.ipa`,
5. uploads the IPA as a workflow artifact. On `v*` tags it also attaches the IPA to a GitHub Release.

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
5. Download `EmbedServer.ipa` from the latest [Release](../../releases) on the iPad, or copy it over. Then in AltStore:
   *My Apps → +* → pick the IPA. AltStore re-signs it with your Apple ID.
6. **Refresh every 7 days.** Free-account signatures expire after 7 days. Leave AltServer running on the PC on the same
   Wi-Fi with iTunes Wi-Fi sync on. AltStore refreshes in the background, or you can open AltStore and tap *Refresh All*.
   If it expires the app will not launch until refreshed. Your downloaded model stays.

Free Apple IDs are limited to 3 sideloaded apps (AltStore counts as one) and 10 App IDs per 7 days. If AltStore refuses one
of the memory entitlements for a free account, the app still installs but the memory limit may be too low for large
models. In that case use a smaller quant (e.g. Q4_K_M).

## Recommended iPad settings

- *Settings → Display & Brightness → Auto-Lock → Never* (the app also disables the idle timer while open).
- *Settings → Battery → Charging → 80% limit* (or *Optimized*), since it will stay on the charger.
- **Guided Access** (*Settings → Accessibility → Guided Access*): turn on, open Embed Server, triple-click the top button
  → *Start*. This pins the app in the foreground so the server is not stopped.
- Give the iPad a DHCP reservation on your router so the IP stays fixed for clients.
- Low Power Mode off. Keep the iPad on Wi-Fi (not "Private Wi-Fi Address" rotating, or set it to *Fixed*).

## License

MIT
