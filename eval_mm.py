"""Multimodal eval on MMSpec via sglang + Qwen3-VL-2B-Instruct (no draft).

By default launches an sglang server as a subprocess and drives the
OpenAI-compatible chat-completions API. Per-sample records (input text,
image size, image/text token counts, total input tokens, output text
and output tokens) stream to ``result/mmspec_<timestamp>.jsonl``; an
aggregate summary with averages is written to a sibling ``_summary.json``
and printed to stdout.

Image vs text token split is computed locally via the HF processor
(counting ``<|image_pad|>`` occurrences in the rendered input_ids);
total input tokens come from the server's ``usage.prompt_tokens``.

Usage:
    # Self-contained (server + eval in one go):
    python eval_mm.py

    # Or with an externally-launched server:
    python -m sglang.launch_server \\
        --model-path Qwen/Qwen3-VL-2B-Instruct \\
        --port 30000 --trust-remote-code &
    python eval_mm.py --no-launch-server --base-url http://127.0.0.1:30000/v1
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm


def load_mmspec(data_folder: str) -> list[dict]:
    jsonl_path = Path(data_folder) / "mmspec.jsonl"
    images_dir = Path(data_folder) / "images"
    samples: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as fin:
        for line_no, raw in enumerate(fin, 1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            image_field = row.get("image")
            if not image_field:
                raise ValueError(f"{jsonl_path}:{line_no} missing `image` field")
            turns = row.get("turns")
            if not isinstance(turns, list) or not turns:
                raise ValueError(f"{jsonl_path}:{line_no} missing `turns` list")
            row["image_path"] = str(images_dir / image_field)
            samples.append(row)
    return samples


def image_to_data_url(path: str, max_size: int | None = None) -> str:
    """Encode an image file as a data URL for the OpenAI-compatible API.

    By default the original file bytes are sent verbatim (no re-encoding) so
    the server sees exactly what's on disk. When ``max_size`` is set, the
    image is downscaled and re-encoded as PNG (lossless) to preserve pixel
    fidelity for the VLM.
    """
    if max_size is None:
        with open(path, "rb") as fin:
            raw = fin.read()
        ext = Path(path).suffix.lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")

    with Image.open(path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.BICUBIC)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def wait_for_port(host: str, port: int, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=5):
                return True
        except OSError:
            time.sleep(3)
    return False


def wait_for_server_health(
    host: str, port: int, timeout: float = 600.0, interval: float = 2.0
) -> bool:
    """Poll ``GET /health`` until it returns 200 (or timeout).

    More reliable than ``wait_for_port`` + sleep: a bound TCP socket does
    not imply the server has finished loading weights and is ready to
    serve requests.
    """
    import httpx

    deadline = time.time() + timeout
    url = f"http://{host}:{port}/health"
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=5.0)
            if r.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(interval)
    return False


def load_seen_qids(path: Path) -> set:
    """Read a result JSONL and collect all seen ``question_id`` values.

    Used for resume: if the output file already exists, samples whose
    ``question_id`` is present are skipped instead of being recomputed.
    """
    seen: set = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(json.loads(line).get("question_id"))
            except json.JSONDecodeError:
                pass
    return seen


def launch_sglang_server(
    *,
    model_path: str,
    host: str,
    port: int,
    tp_size: int,
    mem_fraction_static: float,
    attention_backend: str | None,
    max_total_tokens: int | None,
    context_length: int | None,
    extra_args: list[str] | None,
    log_file: Path,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--trust-remote-code",
        "--mem-fraction-static",
        f"{mem_fraction_static}",
    ]
    if tp_size > 1:
        cmd += ["--tp", str(tp_size)]
    if attention_backend:
        cmd += ["--attention-backend", attention_backend]
    if max_total_tokens is not None:
        cmd += ["--max-total-tokens", str(max_total_tokens)]
    if context_length is not None:
        cmd += ["--context-length", str(context_length)]
    if extra_args:
        cmd += extra_args
    log_handle = log_file.open("ab")
    return subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)


class TokenAnalyzer:
    """Renders the chat template locally to split prompt tokens into image/text.

    The total count matches what sglang reports; the image/text split comes
    from counting ``<|image_pad|>`` occurrences in the rendered input_ids.
    """

    def __init__(self, model_path: str, enable_thinking: bool = False):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.enable_thinking = enable_thinking
        image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        # convert_tokens_to_ids returns the unk token id when not found; guard.
        if not isinstance(image_token_id, int) or image_token_id < 0:
            raise RuntimeError(
                "tokenizer has no `<|image_pad|>` token; cannot split image tokens"
            )
        self.image_token_id = image_token_id

    def analyze(self, image: Image.Image, prompt_text: str) -> dict[str, int]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        rendered = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        inputs = self.processor(
            images=[image], text=[rendered], return_tensors="pt"
        )
        input_ids = inputs["input_ids"][0]
        total = int(len(input_ids))
        image_tokens = int((input_ids == self.image_token_id).sum().item())
        return {
            "total_input_tokens": total,
            "image_tokens": image_tokens,
            "input_text_tokens": total - image_tokens,
        }


def query_one(
    *,
    client,
    model: str,
    sample: dict,
    max_new_tokens: int,
    temperature: float,
    image_max_size: int | None,
    analyzer: TokenAnalyzer | None,
) -> dict[str, Any]:
    image_path = sample["image_path"]
    prompt_text = sample["turns"][0]

    with Image.open(image_path) as img:
        image_size = {"width": int(img.width), "height": int(img.height)}
        img_rgb = img.convert("RGB") if img.mode != "RGB" else img.copy()

    image_data_url = image_to_data_url(image_path, max_size=image_max_size)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    token_split: dict[str, int | None] = {
        "image_tokens": None,
        "input_text_tokens": None,
    }
    if analyzer is not None:
        try:
            info = analyzer.analyze(img_rgb, prompt_text)
            token_split = info
        except Exception as exc:  # noqa: BLE001 - keep running, leave split empty
            print(
                f"[eval_mm] analyzer failed for {sample['id']}: {exc}",
                file=sys.stderr,
            )

    output = ""
    completion_tokens = 0
    prompt_tokens = 0
    status = "ok"
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=1.0,
        )
        choice = resp.choices[0]
        output = (choice.message.content or "").strip()
        completion_tokens = int(resp.usage.completion_tokens)
        prompt_tokens = int(resp.usage.prompt_tokens)
    except Exception as exc:  # noqa: BLE001 - log per-sample and continue
        status = f"error: {exc}"

    # Prefer server-reported total; fall back to local count when request failed.
    total_input_tokens = prompt_tokens or token_split.get("total_input_tokens") or 0

    return {
        "question_id": sample["id"],
        "topic": sample.get("topic"),
        "category": sample.get("category"),
        "input_text": prompt_text,
        "image": sample["image"],
        "image_size": image_size,
        "input_text_tokens": token_split.get("input_text_tokens"),
        "image_tokens": token_split.get("image_tokens"),
        "total_input_tokens": total_input_tokens,
        "output_text": output,
        "output_tokens": completion_tokens,
        "status": status,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-path", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--data-folder", default="eval_datasets/mmspec")
    parser.add_argument("--output-dir", default="result")
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help=(
            "Explicit result JSONL path. If the file already exists, samples "
            "whose question_id is present are skipped (resume mode). If unset, "
            "a timestamped path under --output-dir is used (no resume)."
        ),
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None, help="Cap sample count (smoke testing).")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--image-max-size",
        type=int,
        default=None,
        help="Optional max edge for downscaling images before base64 encoding.",
    )
    parser.add_argument(
        "--launch-server",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Launch sglang as subprocess (default). Use --no-launch-server to point at --base-url.",
    )
    parser.add_argument(
        "--skip-token-analysis",
        action="store_true",
        help="Skip local processor-based image/text token split (only total tokens will be recorded).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--api-key", default="sk-eval-mm")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=0.8,
        help=(
            "Static GPU memory fraction for sglang. Safe to keep high when "
            "--max-total-tokens caps the actual KV cache allocation."
        ),
    )
    parser.add_argument(
        "--attention-backend",
        type=str,
        default="flashinfer",
        help=(
            "sglang attention backend. 'flashinfer' gives best throughput but "
            "needs JIT compile on sm_120; 'triton' is the fallback."
        ),
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=4096,
        help=(
            "Hard cap on sglang KV cache size in tokens. With this set, "
            "--mem-fraction-static can stay high without triggering OOM during "
            "init_memory_pool on Blackwell + PyTorch 2.9.1."
        ),
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Optional explicit --context-length for sglang (model max sequence length).",
    )
    parser.add_argument(
        "--sglang-arg",
        action="append",
        default=None,
        help="Extra arg(s) to forward to sglang.launch_server. Repeatable, e.g., --sglang-arg=--disable-cuda-graph.",
    )
    parser.add_argument(
        "--server-startup-timeout",
        type=float,
        default=600.0,
        help="Seconds to wait for the sglang server to report healthy via /health.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from openai import OpenAI

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_file:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        timestamp = int(time.time())
        output_path = output_dir / f"mmspec_{timestamp}.jsonl"
    summary_path = output_path.with_name(output_path.stem + "_summary.json")
    server_log = (
        output_dir / f"{output_path.stem}_server.log"
        if args.launch_server
        else None
    )

    seen_qids = load_seen_qids(output_path)
    is_resume = bool(seen_qids)
    print(
        f"[eval_mm] output: {output_path} "
        f"({'resume, ' + str(len(seen_qids)) + ' already done' if is_resume else 'fresh'})",
        flush=True,
    )

    samples = load_mmspec(args.data_folder)
    if args.limit:
        samples = samples[: args.limit]
    pending = [s for s in samples if s["id"] not in seen_qids]
    print(
        f"[eval_mm] loaded {len(samples)} samples from {args.data_folder}, "
        f"{len(pending)} pending",
        flush=True,
    )

    analyzer: TokenAnalyzer | None = None
    if not args.skip_token_analysis:
        try:
            analyzer = TokenAnalyzer(args.model_path)
            print(f"[eval_mm] token analyzer ready (image_pad id={analyzer.image_token_id})", flush=True)
        except Exception as exc:
            print(f"[eval_mm] token analyzer unavailable: {exc}", file=sys.stderr)

    server_proc: subprocess.Popen | None = None
    if args.launch_server:
        print(
            f"[eval_mm] launching sglang server: model={args.model_path} "
            f"tp={args.tensor_parallel_size} port={args.port} "
            f"mem={args.mem_fraction_static} attn={args.attention_backend} "
            f"max_total_tokens={args.max_total_tokens} log={server_log}",
            flush=True,
        )
        server_proc = launch_sglang_server(
            model_path=args.model_path,
            host=args.host,
            port=args.port,
            tp_size=args.tensor_parallel_size,
            mem_fraction_static=args.mem_fraction_static,
            attention_backend=args.attention_backend,
            max_total_tokens=args.max_total_tokens,
            context_length=args.context_length,
            extra_args=args.sglang_arg,
            log_file=server_log,
        )
        if not wait_for_server_health(
            args.host, args.port, timeout=args.server_startup_timeout
        ):
            server_proc.terminate()
            raise SystemExit(
                f"sglang server did not become healthy within {args.server_startup_timeout}s; "
                f"see {server_log}"
            )
        base_url = f"http://{args.host}:{args.port}/v1"
    else:
        base_url = args.base_url

    client = OpenAI(base_url=base_url, api_key=args.api_key, timeout=600.0)

    def shutdown_server() -> None:
        if server_proc is not None:
            print("[eval_mm] shutting down sglang server", flush=True)
            server_proc.terminate()
            try:
                server_proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server_proc.kill()

    accum = {
        "num_samples": 0,
        "num_errors": 0,
        "total_completion_tokens": 0,
        "total_input_tokens": 0,
        "total_image_tokens": 0,
        "total_input_text_tokens": 0,
        "count_image_tokens": 0,  # samples where the split was available
    }
    topic_output_tokens: dict[str, list[int]] = {}

    if not pending:
        print("[eval_mm] nothing to do (all samples already in output file)", flush=True)
    else:
        write_mode = "a" if is_resume else "w"
        try:
            with output_path.open(write_mode, encoding="utf-8") as fout, ThreadPoolExecutor(
                max_workers=args.concurrency
            ) as pool:
                futures = {
                    pool.submit(
                        query_one,
                        client=client,
                        model=args.model_path,
                        sample=s,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        image_max_size=args.image_max_size,
                        analyzer=analyzer,
                    ): s
                    for s in pending
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc="eval"):
                    record = fut.result()
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
        finally:
            shutdown_server()

    # Read back the full output file so the summary reflects every record,
    # including those produced by previous runs (resume case).
    all_records: list[dict[str, Any]] = []
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    all_records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    for record in all_records:
        accum["num_samples"] += 1
        accum["total_completion_tokens"] += int(record.get("output_tokens") or 0)
        accum["total_input_tokens"] += int(record.get("total_input_tokens") or 0)
        if record.get("image_tokens") is not None:
            accum["count_image_tokens"] += 1
            accum["total_image_tokens"] += int(record["image_tokens"])
            accum["total_input_text_tokens"] += int(record.get("input_text_tokens") or 0)
        if not str(record.get("status", "ok")).startswith("ok"):
            accum["num_errors"] += 1
        topic = record.get("topic") or "unknown"
        topic_output_tokens.setdefault(topic, []).append(
            int(record.get("output_tokens") or 0)
        )

    n = accum["num_samples"]
    n_split = accum["count_image_tokens"]
    summary = {
        "model": args.model_path,
        "num_samples": n,
        "num_errors": accum["num_errors"],
        "total_input_tokens": accum["total_input_tokens"],
        "avg_total_input_tokens": accum["total_input_tokens"] / n if n else 0.0,
        "avg_image_tokens": (
            accum["total_image_tokens"] / n_split if n_split else None
        ),
        "avg_input_text_tokens": (
            accum["total_input_text_tokens"] / n_split if n_split else None
        ),
        "total_output_tokens": accum["total_completion_tokens"],
        "avg_output_tokens": accum["total_completion_tokens"] / n if n else 0.0,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "concurrency": args.concurrency,
        "output_file": str(output_path),
    }

    # Per-topic output-length breakdown.
    by_topic: dict[str, dict[str, float | int | None]] = {}
    for topic in sorted(topic_output_tokens.keys()):
        toks = topic_output_tokens[topic]
        if not toks:
            continue
        cnt = len(toks)
        mean = sum(toks) / cnt
        variance = sum((t - mean) ** 2 for t in toks) / cnt if cnt > 0 else 0.0
        sorted_toks = sorted(toks)
        median = (
            sorted_toks[cnt // 2]
            if cnt % 2 == 1
            else (sorted_toks[cnt // 2 - 1] + sorted_toks[cnt // 2]) / 2
        )
        by_topic[topic] = {
            "num_samples": cnt,
            "avg_output_tokens": mean,
            "median_output_tokens": median,
            "std_output_tokens": variance**0.5,
            "min_output_tokens": min(toks),
            "max_output_tokens": max(toks),
            "total_output_tokens": sum(toks),
        }
    summary["by_topic"] = by_topic

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Pretty-print topic table to stdout for quick scanning.
    if by_topic:
        from prettytable import PrettyTable
        table = PrettyTable()
        table.field_names = [
            "topic",
            "n",
            "avg",
            "median",
            "std",
            "min",
            "max",
        ]
        for topic, stats in by_topic.items():
            table.add_row([
                topic,
                stats["num_samples"],
                f"{stats['avg_output_tokens']:.1f}",
                f"{stats['median_output_tokens']:.1f}",
                f"{stats['std_output_tokens']:.1f}",
                stats["min_output_tokens"],
                stats["max_output_tokens"],
            ])
        print("\n=== Output tokens by topic ===")
        print(table.get_string())

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
