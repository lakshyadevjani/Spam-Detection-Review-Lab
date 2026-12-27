# Security and privacy notes

The default app binds to localhost, disables Flask debug, checks host and browser POST origin, applies a restrictive content-security policy and no-store headers. Submitted text is processed in memory; application code does not log or persist it, and analysis responses do not echo the text. Browser text can remain in the input until cleared. Other host, browser or proxy software may still log requests; this is not a guarantee of anonymity. Only synthetic held-out examples are served by the sample endpoint.

Requests are bounded (8,000 UTF-8 bytes per message, 100 messages per batch, 256,000-byte request maximum) and inference is limited to one concurrent scoring operation. CSV output contains generated row numbers, labels, scores and cue codes rather than uploaded cells, avoiding formula injection through raw text. No received links are fetched or clicked. Dependencies are pinned for repeatability; CI runs regression tests and training smoke checks.

Never submit actual credentials or private messages unless authorized. Do not deploy the development server publicly. A real deployment would require production serving, HTTPS, access control, rate limiting, monitoring, privacy review and continuous security updates. No binary serialization from external sources is trusted. The separately retained legacy repository and its data/history are outside the scope of this copy.

## Hosted boundary

The public Flask factory requires a synthetic model and an exact configured HTTPS origin. Its template exposes only fictional presets and a fixed 12-example batch, and its API independently rejects arbitrary text, custom corpus and file uploads. All five predictions still run in the original Python engine. CSV export contains generated metadata only. The Gunicorn deployment uses one worker, one concurrent inference, bounded numerical threads, an 8 KiB request maximum and a shared 120-scoring-request/minute in-memory cap. No client addresses or private input are stored by application logic. The cap can temporarily deny service to other visitors during abuse and resets at process restart. This is not an authenticated production filtering service.
