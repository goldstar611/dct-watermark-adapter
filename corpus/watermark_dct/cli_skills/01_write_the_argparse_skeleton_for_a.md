---
id: watermark_dct/cli_skills/01_write_the_argparse_skeleton_for_a
category: cli_skill
domain: watermark_dct
split: train
tags:
- cli_skill
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
Write the argparse skeleton for a command line tool with two subcommands: embed (--input --output --message --key, key default 0) and extract (--input --key, key default 0). On extract, print only the recovered text.
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
```python
import argparse

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ep = sub.add_parser("embed")
    ep.add_argument("--input", required=True)
    ep.add_argument("--output", required=True)
    ep.add_argument("--message", required=True)
    ep.add_argument("--key", type=int, default=0)
    xp = sub.add_parser("extract")
    xp.add_argument("--input", required=True)
    xp.add_argument("--key", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "embed":
        embed(args.input, args.output, args.message, args.key)
    else:
        print(extract(args.input, args.key))

if __name__ == "__main__":
    main()
```
<!-- corpus:answer:end -->
