---
id: watermark_dct/cli_debugs/24_a_cli_watermark_tool_fails_when
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool fails when run without an explicit key:

```
$ python watermark_v7.py extract --input test.png
usage: watermark_v7.py extract [-h] --input INPUT --key KEY
watermark_v7.py extract: error: the following arguments are required: --key
```

Both subparsers declare `--key` with `required=True`. What is wrong and how do you fix it?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The CLI contract says `--key` is optional and defaults to `0` for both `embed` and
`extract`; marking it `required=True` overrides the default and wrongly rejects the
documented command.

In both subparsers, remove `required=True` and set `default=0`:

```python
embed_parser.add_argument("--key", type=int, default=0, help="Watermark key (default: 0)")
extract_parser.add_argument("--key", type=int, default=0, help="Watermark key (default: 0)")
```

Then `embed --input IN --output OUT --message TEXT` and
`extract --input OUT` must both work with key `0`, while explicit `--key 7` still uses
`7` consistently in both commands.
<!-- corpus:answer:end -->
