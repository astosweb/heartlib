#!/usr/bin/env python3
"""HeartMuLa local Gradio web UI — tuned for vast.ai + single RTX 3090 (24GB)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import zipfile
from itertools import product
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import gradio as gr
import torch
from heartlib import HeartMuLaGenPipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LYRICS = (ROOT / "assets" / "lyrics.txt").read_text(encoding="utf-8")
DEFAULT_TAGS = (ROOT / "assets" / "tags.txt").read_text(encoding="utf-8").strip()

BATCH_SEP = "---"
MAX_BATCH_JOBS = int(os.getenv("HEARTMULA_MAX_BATCH_JOBS", "200"))

_pipe: HeartMuLaGenPipeline | None = None
_pipe_lock = threading.Lock()
_gen_lock = threading.Lock()

ARGS: argparse.Namespace


def _bar(pct: float, width: int = 20) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    return "█" * filled + "░" * (width - filled)


def _nvidia_smi_rows() -> Dict[int, Dict[str, str]]:
    """Best-effort util/temp/mem from nvidia-smi, keyed by GPU index."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,utilization.memory,temperature.gpu,memory.used,memory.total,name",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return {}
    rows: Dict[int, Dict[str, str]] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        rows[idx] = {
            "util": parts[1],
            "mem_util": parts[2],
            "temp": parts[3],
            "mem_used_mib": parts[4],
            "mem_total_mib": parts[5],
            "name": parts[6],
        }
    return rows


def gpu_status() -> str:
    """Markdown snapshot of GPU VRAM / util for the web UI."""
    busy = _gen_lock.locked()
    job = "🟢 generating" if busy else "idle"

    if not torch.cuda.is_available():
        return f"**GPU:** CUDA not available · job: {job}"

    smi = _nvidia_smi_rows()
    blocks: List[str] = [f"**Job:** {job}"]

    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        name = props.name
        free_b, total_b = torch.cuda.mem_get_info(i)
        used_b = total_b - free_b
        used_gb = used_b / (1024**3)
        total_gb = total_b / (1024**3)
        pct = (used_b / total_b * 100.0) if total_b else 0.0
        alloc_gb = torch.cuda.memory_allocated(i) / (1024**3)
        reserved_gb = torch.cuda.memory_reserved(i) / (1024**3)

        extra = ""
        row = smi.get(i)
        if row:
            name = row.get("name") or name
            extra = (
                f" · util **{row['util']}%** · mem util {row['mem_util']}% · "
                f"**{row['temp']}°C**"
            )

        blocks.append(
            f"**GPU {i} · {name}**  \n"
            f"`{_bar(pct)}` **{used_gb:.1f} / {total_gb:.1f} GB** ({pct:.0f}% VRAM)"
            f"{extra}  \n"
            f"PyTorch allocated `{alloc_gb:.1f} GB` · reserved `{reserved_gb:.1f} GB`"
        )

    return "\n\n".join(blocks)


def str2dtype(value: str) -> torch.dtype:
    value = value.lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if value not in mapping:
        raise argparse.ArgumentTypeError(f"Dtype not recognized: {value}")
    return mapping[value]


def parse_args():
    parser = argparse.ArgumentParser(description="HeartMuLa Gradio web UI")
    parser.add_argument("--model_path", type=str, default=os.getenv("HEARTMULA_MODEL_PATH", "./ckpt"))
    parser.add_argument("--version", type=str, default=os.getenv("HEARTMULA_VERSION", "3B"))
    parser.add_argument(
        "--listen",
        type=str,
        default=os.getenv("HEARTMULA_LISTEN", "0.0.0.0"),
        help="Bind address (0.0.0.0 for vast.ai)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "7860")),
        help="Local listen port (vast.ai: open this port; public map is VAST_TCP_PORT_<port>)",
    )
    parser.add_argument(
        "--share",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("GRADIO_SHARE", os.getenv("SHARE", "0")) in ("1", "true", "True"),
        help="Gradio public tunnel (works without opening vast.ai ports)",
    )
    parser.add_argument("--mula_device", type=str, default=os.getenv("MULA_DEVICE", "cuda"))
    parser.add_argument("--codec_device", type=str, default=os.getenv("CODEC_DEVICE", "cuda"))
    parser.add_argument("--mula_dtype", type=str2dtype, default=str2dtype(os.getenv("MULA_DTYPE", "bf16")))
    parser.add_argument("--codec_dtype", type=str2dtype, default=str2dtype(os.getenv("CODEC_DTYPE", "fp32")))
    parser.add_argument(
        "--lazy_load",
        action=argparse.BooleanOptionalAction,
        # Keep weights resident by default so consecutive songs skip reload.
        default=os.getenv("LAZY_LOAD", "0") in ("1", "true", "True"),
        help="Unload after each song to save VRAM (slower). Default: keep models in GPU memory.",
    )
    return parser.parse_args()


def get_pipe(args: argparse.Namespace) -> HeartMuLaGenPipeline:
    global _pipe
    with _pipe_lock:
        if _pipe is None:
            print(
                f"Loading HeartMuLa from {args.model_path} "
                f"(version={args.version}, lazy_load={args.lazy_load})"
            )
            _pipe = HeartMuLaGenPipeline.from_pretrained(
                args.model_path,
                device={
                    "mula": torch.device(args.mula_device),
                    "codec": torch.device(args.codec_device),
                },
                dtype={
                    "mula": args.mula_dtype,
                    "codec": args.codec_dtype,
                },
                version=args.version,
                lazy_load=args.lazy_load,
            )
        return _pipe


def split_batch_blocks(text: str) -> List[str]:
    """Split styles/lyrics on lines that are only --- (or more dashes)."""
    if not text or not text.strip():
        return []
    parts = re.split(r"(?m)^\s*-{3,}\s*$", text)
    return [p.strip() for p in parts if p.strip()]


def slugify(text: str, max_len: int = 40) -> str:
    text = text.lower().strip().replace(",", "-")
    text = re.sub(r"[^a-z0-9._-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-")
    return (text or "item")[:max_len]


def build_jobs(
    styles: Sequence[str],
    lyrics_list: Sequence[str],
    mode: str,
) -> List[Tuple[str, str]]:
    if not styles:
        raise gr.Error("Add at least one style (tags). Separate entries with a --- line.")
    if not lyrics_list:
        raise gr.Error("Add at least one lyrics block. Separate songs with a --- line.")

    mode = (mode or "pair").lower()
    if mode == "cross":
        jobs = list(product(styles, lyrics_list))
    else:
        # pair: zip; if unequal lengths, recycle the shorter list
        n = max(len(styles), len(lyrics_list))
        jobs = [
            (styles[i % len(styles)], lyrics_list[i % len(lyrics_list)])
            for i in range(n)
        ]
        if len(styles) != len(lyrics_list):
            print(
                f"Pair mode: styles={len(styles)} lyrics={len(lyrics_list)} → "
                f"{n} jobs (shorter list recycled)"
            )

    if len(jobs) > MAX_BATCH_JOBS:
        raise gr.Error(
            f"Batch would run {len(jobs)} jobs (max {MAX_BATCH_JOBS}). "
            "Shrink the lists, use Pair instead of Cross, or set HEARTMULA_MAX_BATCH_JOBS."
        )
    return jobs


def _run_one(
    pipe: HeartMuLaGenPipeline,
    lyrics: str,
    tags: str,
    save_path: str,
    max_audio_length_ms: int,
    topk: int,
    temperature: float,
    cfg_scale: float,
) -> None:
    with torch.no_grad():
        pipe(
            {"lyrics": lyrics, "tags": tags},
            max_audio_length_ms=int(max_audio_length_ms),
            save_path=save_path,
            topk=int(topk),
            temperature=float(temperature),
            cfg_scale=float(cfg_scale),
        )


def _downloadable_mp3(src: str, tags: str, lyrics: str, index: int | None = None) -> str:
    """Copy generated audio to a stable, friendly filename for Gradio File download."""
    first_line = lyrics.splitlines()[0] if lyrics.strip() else "song"
    stem = f"{slugify(tags)}_{slugify(first_line)}"
    if index is not None:
        stem = f"{index:03d}_{stem}"
    dest_dir = Path(tempfile.mkdtemp(prefix="heartmula-dl-"))
    dest = dest_dir / f"heartmula_{stem}.mp3"
    shutil.copy2(src, dest)
    return str(dest)


def generate(
    lyrics: str,
    tags: str,
    max_audio_length_ms: int,
    topk: int,
    temperature: float,
    cfg_scale: float,
    progress=gr.Progress(track_tqdm=True),
):
    lyrics = (lyrics or "").strip()
    tags = (tags or "").strip()
    if not lyrics:
        raise gr.Error("Add lyrics first (use [Verse] / [Chorus] section markers).")
    if not tags:
        raise gr.Error("Add tags (comma-separated, no spaces), e.g. piano,happy,pop.")

    progress(0.02, desc="Waiting for GPU…")
    if not _gen_lock.acquire(blocking=False):
        raise gr.Error("Another generation is running. Wait for it to finish.")

    try:
        pipe = get_pipe(ARGS)
        out = tempfile.NamedTemporaryFile(prefix="heartmula-", suffix=".mp3", delete=False)
        out.close()
        progress(0.05, desc="Generating music (RTF ≈ 1.0)…")
        _run_one(
            pipe,
            lyrics=lyrics,
            tags=tags,
            save_path=out.name,
            max_audio_length_ms=max_audio_length_ms,
            topk=topk,
            temperature=temperature,
            cfg_scale=cfg_scale,
        )
        download_path = _downloadable_mp3(out.name, tags, lyrics)
        progress(1.0, desc="Done")
        duration_s = int(max_audio_length_ms) // 1000
        status = (
            f"**Done.** Target length up to ~{duration_s}s.  \n"
            f"Use **Download MP3** below (or the audio player download button)."
        )
        return out.name, download_path, status
    except Exception as exc:
        raise gr.Error(f"Generation failed: {exc}") from exc
    finally:
        _gen_lock.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def preview_batch(styles_text: str, lyrics_text: str, mode: str) -> str:
    styles = split_batch_blocks(styles_text)
    lyrics_list = split_batch_blocks(lyrics_text)
    try:
        jobs = build_jobs(styles, lyrics_list, mode)
    except gr.Error as exc:
        return f"**Cannot run:** {exc}"
    est_min = max(1, (len(jobs) * 120) // 60)  # rough: ~2 min/song at 120s target
    return (
        f"**{len(styles)}** styles · **{len(lyrics_list)}** lyrics · "
        f"**{len(jobs)}** jobs ({mode}) · rough wall time ≥ ~{est_min} min "
        f"(RTF ≈ 1, scales with max length)"
    )


def generate_batch(
    styles_text: str,
    lyrics_text: str,
    mode: str,
    max_audio_length_ms: int,
    topk: int,
    temperature: float,
    cfg_scale: float,
    progress=gr.Progress(track_tqdm=True),
):
    styles = split_batch_blocks(styles_text)
    lyrics_list = split_batch_blocks(lyrics_text)
    jobs = build_jobs(styles, lyrics_list, mode)

    progress(0.01, desc=f"Waiting for GPU · {len(jobs)} jobs…")
    if not _gen_lock.acquire(blocking=False):
        raise gr.Error("Another generation is running. Wait for it to finish.")

    out_dir = Path(tempfile.mkdtemp(prefix="heartmula-batch-"))
    rows = []
    audio_paths: List[str] = []

    try:
        pipe = get_pipe(ARGS)
        for i, (tags, lyrics) in enumerate(jobs, start=1):
            name = f"{i:03d}_{slugify(tags)}_{slugify(lyrics.splitlines()[0] if lyrics else 'song')}.mp3"
            save_path = out_dir / name
            progress(
                (i - 1) / len(jobs),
                desc=f"Job {i}/{len(jobs)} · {tags[:48]}",
            )
            try:
                _run_one(
                    pipe,
                    lyrics=lyrics,
                    tags=tags,
                    save_path=str(save_path),
                    max_audio_length_ms=max_audio_length_ms,
                    topk=topk,
                    temperature=temperature,
                    cfg_scale=cfg_scale,
                )
                status = "ok"
                audio_paths.append(str(save_path))
            except Exception as exc:
                status = f"error: {exc}"
                print(f"Batch job {i} failed: {exc}")
            rows.append(
                {
                    "index": i,
                    "filename": name if status == "ok" else "",
                    "tags": tags,
                    "lyrics_preview": lyrics[:120].replace("\n", " "),
                    "status": status,
                }
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # manifest + csv
        (out_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "mode": mode,
                    "jobs": len(jobs),
                    "max_audio_length_ms": int(max_audio_length_ms),
                    "topk": int(topk),
                    "temperature": float(temperature),
                    "cfg_scale": float(cfg_scale),
                    "results": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        with (out_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=["index", "filename", "tags", "lyrics_preview", "status"],
            )
            writer.writeheader()
            writer.writerows(rows)

        zip_path = Path(tempfile.mkdtemp(prefix="heartmula-zip-")) / "heartmula_batch.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in out_dir.iterdir():
                zf.write(path, arcname=path.name)

        ok = sum(1 for r in rows if r["status"] == "ok")
        fail = len(rows) - ok
        status_md = (
            f"**Batch done:** {ok}/{len(rows)} ok"
            + (f", {fail} failed" if fail else "")
            + "  \nDownload the **ZIP** (all tracks + manifest) or individual MP3s below."
        )
        progress(1.0, desc="Done")
        return str(zip_path), audio_paths, status_md
    except Exception as exc:
        raise gr.Error(f"Batch failed: {exc}") from exc
    finally:
        _gen_lock.release()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


DEFAULT_BATCH_STYLES = "\n---\n".join(
    [
        DEFAULT_TAGS,
        "rock,energetic,electricguitar,drums,malevocal",
        "lofi,chill,piano,soft,femalevocal",
    ]
)

DEFAULT_BATCH_LYRICS = f"{DEFAULT_LYRICS.strip()}\n\n---\n\n" + (
    "[Verse]\nThunder rolling down the avenue\nNeon signs are burning through the blue\n\n"
    "[Chorus]\nRaise it louder, let the night ignite\nWe are running with the city lights\n\n"
    "---\n\n"
    "[Verse]\nRain on the window, coffee gone cold\nPages of a story left half told\n\n"
    "[Chorus]\nSlow down, breathe in the quiet sound\nLet the evening settle all around"
)

EXAMPLES = [
    [DEFAULT_TAGS, DEFAULT_LYRICS],
    [
        "rock,energetic,electricguitar,drums,malevocal",
        "[Verse]\nThunder rolling down the avenue\nNeon signs are burning through the blue\n\n"
        "[Chorus]\nRaise it louder, let the night ignite\nWe are running with the city lights",
    ],
    [
        "lofi,chill,piano,soft,femalevocal",
        "[Verse]\nRain on the window, coffee gone cold\nPages of a story left half told\n\n"
        "[Chorus]\nSlow down, breathe in the quiet sound\nLet the evening settle all around",
    ],
]


def _settings_accordion():
    with gr.Accordion("Generation settings", open=False):
        max_audio_length_ms = gr.Slider(
            30_000,
            240_000,
            value=120_000,
            step=10_000,
            label="Max audio length (ms)",
            info="Longer = more wall time. ~120s is a good 3090 start.",
        )
        topk = gr.Slider(1, 100, value=50, step=1, label="Top-k")
        temperature = gr.Slider(0.1, 2.0, value=1.0, step=0.05, label="Temperature")
        cfg_scale = gr.Slider(1.0, 5.0, value=1.5, step=0.1, label="CFG scale")
    return max_audio_length_ms, topk, temperature, cfg_scale


def build_ui() -> gr.Blocks:
    css = """
    .gradio-container { max-width: 1040px !important; }
    #gpu-status {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.92rem;
      padding: 10px 14px;
      border: 1px solid rgba(127,127,127,.35);
      border-radius: 10px;
      background: rgba(127,127,127,.08);
    }
    """
    with gr.Blocks(title="HeartMuLa Web UI") as demo:
        gr.Markdown(
            "# HeartMuLa\n"
            "Local open-weight music generation. Single song or **batch** (many styles × lyrics). "
            "Checkpoints stay in GPU memory between songs. MuLa `bf16`, Codec `fp32`."
        )
        with gr.Row():
            gpu_md = gr.Markdown(gpu_status(), elem_id="gpu-status")
            refresh_gpu = gr.Button("Refresh GPU", scale=0, min_width=120)
        refresh_gpu.click(gpu_status, outputs=gpu_md)
        demo.load(gpu_status, outputs=gpu_md)
        # Auto-refresh every 2s when Gradio Timer is available
        try:
            timer = gr.Timer(value=2, active=True)
            timer.tick(gpu_status, outputs=gpu_md)
        except Exception:
            pass

        with gr.Tab("Single"):
            with gr.Row():
                with gr.Column(scale=3):
                    tags = gr.Textbox(
                        label="Tags",
                        value=DEFAULT_TAGS,
                        max_lines=2,
                        info="Comma-separated, no spaces. Example: piano,happy,wedding",
                    )
                    lyrics = gr.Textbox(
                        label="Lyrics",
                        value=DEFAULT_LYRICS,
                        lines=14,
                        info="Use [Intro] [Verse] [Prechorus] [Chorus] [Bridge] [Outro]",
                    )
                    max_len_s, topk_s, temp_s, cfg_s = _settings_accordion()
                    button = gr.Button("Generate", variant="primary")
                    gr.Examples(EXAMPLES, inputs=[tags, lyrics], label="Examples")
                with gr.Column(scale=2):
                    try:
                        audio = gr.Audio(
                            label="Output",
                            type="filepath",
                            interactive=False,
                            show_download_button=True,
                        )
                    except TypeError:
                        audio = gr.Audio(
                            label="Output",
                            type="filepath",
                            interactive=False,
                        )
                    download = gr.File(
                        label="Download MP3",
                        file_count="single",
                        interactive=False,
                    )
                    status = gr.Markdown("Ready.")

            button.click(
                generate,
                inputs=[lyrics, tags, max_len_s, topk_s, temp_s, cfg_s],
                outputs=[audio, download, status],
                concurrency_limit=1,
            )

        with gr.Tab("Batch"):
            gr.Markdown(
                "Put **one style per block** and **one song lyrics per block**, separated by a line "
                "with only `---`. "
                "**Pair** = style₁+lyrics₁, style₂+lyrics₂, … (shorter list recycles). "
                "**Cross** = every style × every lyrics (10×10 = 100 jobs)."
            )
            with gr.Row():
                with gr.Column():
                    batch_styles = gr.Textbox(
                        label="Styles (tags)",
                        value=DEFAULT_BATCH_STYLES,
                        lines=10,
                        info="One style line/block per entry. Separate with ---",
                    )
                    batch_lyrics = gr.Textbox(
                        label="Lyrics",
                        value=DEFAULT_BATCH_LYRICS,
                        lines=16,
                        info="Full song text per block. Separate with ---",
                    )
                    batch_mode = gr.Radio(
                        choices=["pair", "cross"],
                        value="pair",
                        label="Combine mode",
                    )
                    max_len_b, topk_b, temp_b, cfg_b = _settings_accordion()
                    with gr.Row():
                        preview_btn = gr.Button("Count jobs")
                        batch_btn = gr.Button("Run batch", variant="primary")
                with gr.Column():
                    batch_preview = gr.Markdown("Press **Count jobs** to preview.")
                    batch_zip = gr.File(
                        label="Download ZIP (all MP3s + manifest)",
                        file_count="single",
                        interactive=False,
                    )
                    batch_files = gr.File(
                        label="Download individual MP3s",
                        file_count="multiple",
                        interactive=False,
                    )
                    batch_status = gr.Markdown("")

            preview_btn.click(
                preview_batch,
                inputs=[batch_styles, batch_lyrics, batch_mode],
                outputs=[batch_preview],
            )
            for trigger in (batch_styles, batch_lyrics, batch_mode):
                trigger.change(
                    preview_batch,
                    inputs=[batch_styles, batch_lyrics, batch_mode],
                    outputs=[batch_preview],
                )
            batch_btn.click(
                generate_batch,
                inputs=[
                    batch_styles,
                    batch_lyrics,
                    batch_mode,
                    max_len_b,
                    topk_b,
                    temp_b,
                    cfg_b,
                ],
                outputs=[batch_zip, batch_files, batch_status],
                concurrency_limit=1,
            )

        gr.Markdown(
            "Generation is ~real-time (RTF ≈ 1). One GPU job at a time "
            "(single or batch). On vast.ai open the mapped port."
        )

    demo.queue(max_size=8)
    demo._heartmula_css = css  # type: ignore[attr-defined]
    return demo


def main():
    global ARGS
    ARGS = parse_args()
    if not Path(ARGS.model_path).exists():
        raise SystemExit(
            f"Model path not found: {ARGS.model_path}\n"
            "Download checkpoints first (see README), e.g.\n"
            "  hf download --local-dir './ckpt' 'HeartMuLa/HeartMuLaGen'\n"
            "  hf download --local-dir './ckpt/HeartMuLa-oss-3B' 'HeartMuLa/HeartMuLa-oss-3B-happy-new-year'\n"
            "  hf download --local-dir './ckpt/HeartCodec-oss' HeartMuLa/HeartCodec-oss-20260123"
        )

    get_pipe(ARGS)

    demo = build_ui()
    public_ip = os.getenv("PUBLIC_IPADDR") or os.getenv("VAST_TCP_ADDRESS")
    public_port = os.getenv(f"VAST_TCP_PORT_{ARGS.port}")
    print("=" * 60)
    print(f"Listening: http://{ARGS.listen}:{ARGS.port}")
    if public_ip and public_port:
        print(f"vast.ai URL: http://{public_ip}:{public_port}")
        print(f"  (external {public_port} → internal {ARGS.port})")
    elif public_ip:
        print(f"PUBLIC_IPADDR={public_ip}")
        print(f"WARNING: VAST_TCP_PORT_{ARGS.port} is unset.")
        print("  Port is NOT opened on this instance.")
        print("  Fix: edit template / docker options → add  -p 7860:7860")
        print("  Then destroy+recreate OR use IP Port Info for the mapped port.")
        print("  Quick workaround: relaunch with  --share")
    else:
        print("No vast.ai PUBLIC_IPADDR seen.")
        print("  Quick public access: relaunch with  --share")
    if ARGS.share:
        print("Gradio --share enabled (public *.gradio.live link will print below)")
    print("=" * 60)

    launch_kwargs = {
        "server_name": ARGS.listen,
        "server_port": ARGS.port,
        "share": ARGS.share,
        "css": getattr(demo, "_heartmula_css", None),
    }
    try:
        demo.launch(**launch_kwargs)
    except TypeError:
        demo.launch(
            server_name=ARGS.listen,
            server_port=ARGS.port,
            share=ARGS.share,
        )


if __name__ == "__main__":
    main()
