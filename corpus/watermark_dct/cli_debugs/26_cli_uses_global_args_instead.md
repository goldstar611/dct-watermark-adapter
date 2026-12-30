---
id: watermark_dct/cli_debugs/26_cli_uses_global_args_instead
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script fails with the required subcommand-first syntax:

```
$ python3 watermark_v7.py embed --input static/images/lenna.png --message "Hi" --output v7.png
usage: watermark_v7.py [-h] --input INPUT --output OUTPUT [--message MESSAGE] [--key KEY] {embed,extract}
watermark_v7.py: error: the following arguments are required: mode

$ python3 watermark_v7.py extract --input v7.png
usage: watermark_v7.py [-h] --input INPUT --output OUTPUT [--message MESSAGE] [--key KEY] {embed,extract}
watermark_v7.py: error: the following arguments are required: --output
```

It defines one positional `mode` plus global `--input`, `--output` (required), `--message`, and `--key`, instead of subparsers. What is wrong with this CLI structure, and how should the argparse parser be written?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The contract uses the subcommand as the first argument:

```
python watermark.py embed --input IN.png --output OUT.png --message "TEXT" [--key INT]
python watermark.py extract --input IN.png [--key INT]
```

A top-level positional `mode` plus global options makes the command shape wrong: argparse requires `--input` and `--output` globally, so `extract --input v7.png` incorrectly demands `--output`, and `embed` must be placed after global options. Use `add_subparsers` with per-subcommand options:

```python
parser = argparse.ArgumentParser(description="DCT watermark tool")
subparsers = parser.add_subparsers(dest="command", required=True)

embed_parser = subparsers.add_parser("embed")
embed_parser.add_argument("--input", required=True)
embed_parser.add_argument("--output", required=True)
embed_parser.add_argument("--message", required=True)
embed_parser.add_argument("--key", type=int, default=0)

extract_parser = subparsers.add_parser("extract")
extract_parser.add_argument("--input", required=True)
extract_parser.add_argument("--key", type=int, default=0)

args = parser.parse_args()
if args.command == "embed":
    run_embed(args.input, args.output, args.message, args.key)
elif args.command == "extract":
    print(extract_message(args.input, args.key))
```

Keep `--key` optional with default `0` on both subcommands. `extract` must not require `--output` or `--message`; `embed` requires `--input`, `--output`, and `--message`.
<!-- corpus:answer:end -->
