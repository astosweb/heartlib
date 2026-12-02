# HeartMuLa Web UI

Local Gradio UI for music generation. Aimed at **vast.ai** rentals with a single **RTX 3090 (24GB)**.

## Setup

```bash
cd heartlib
pip install -e ".[webui]"
# download checkpoints into ./ckpt (see main README)
```

## Run on vast.ai

1. Rent a GPU instance (RTX 3090 / 24GB+).
2. **Open port 7860** in the image/template docker options (required):

```text
-p 7860:7860 -e OPEN_BUTTON_PORT=7860
```

Without `-p 7860:7860`, the public IP will not reach the UI.

3. On the instance:

```bash
bash webui/launch.sh
```

4. Open the URL printed at startup:

```bash
echo "http://$PUBLIC_IPADDR:$VAST_TCP_PORT_7860"
```

Use the **external** mapped port (`VAST_TCP_PORT_7860`), not `7860`. Check **IP Port Info** on the instance card if unsure.

### Can’t reach public IP?

Instance’ta kontrol:

```bash
echo $PUBLIC_IPADDR
echo $VAST_TCP_PORT_7860   # boşsa port açılmamış demektir
```

Hızlı çözüm (port açmadan Gradio tunnel):

```bash
bash webui/launch.sh --share
# terminalde https://….gradio.live linkini kullan
```

## Batch production

Open the **Batch** tab. Separate styles and lyrics with a `---` line:

```text
piano,happy
---
rock,energetic,drums
---
lofi,chill,piano
```

- **Pair** — style₁+lyrics₁, style₂+lyrics₂, … (shorter list recycles)
- **Cross** — every style × every lyrics (10×10 = 100 jobs)

Outputs a ZIP (`mp3` + `manifest.csv` / `manifest.json`) plus individual files. Cap with `HEARTMULA_MAX_BATCH_JOBS` (default 200).

## RTX 3090 defaults

| Setting | Default | Why |
| --- | --- | --- |
| `--no-lazy_load` | on | Keep checkpoints in VRAM; no reload between songs |
| MuLa dtype | `bf16` | Memory / speed |
| Codec dtype | `fp32` | Audio quality |
| Concurrency | 1 | One job per GPU |

If you OOM, unload after each song (slower):

```bash
python webui/app.py --model_path ./ckpt --lazy_load
# or split across two GPUs:
python webui/app.py --model_path ./ckpt --no-lazy_load --mula_device cuda:0 --codec_device cuda:1
```

## Args

```text
--model_path   Checkpoint root (default ./ckpt or HEARTMULA_MODEL_PATH)
--version      3B (default)
--listen       Bind address (default 0.0.0.0)
--port         HTTP port
--share        Gradio public share link
--lazy_load / --no-lazy_load
--mula_device / --codec_device
--mula_dtype / --codec_dtype
```
