---
id: watermark_dct/cli_debugs/31_message_quotes_newlines_escaped
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
- quoting
- stdout
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark tool embeds this message and recovers it from the PNG, but `extract`
prints a different representation:

```
$ python watermark.py embed --input in.png --output out.png --message $'say "hi"\nline2'
$ python watermark.py extract --input out.png
"say \"hi\"\nline2"
```

The original message was the two lines:

```
say "hi"
line2
```

`extract` ends with `print(json.dumps(message))`. Why does stdout not match the original
message, and what should it print instead?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`json.dumps` (like `repr`) serializes the string for data formats: it adds surrounding
double quotes and escapes the internal `"` and newline as `\"` and `\n`. The CLI contract
requires stdout to be the exact recovered message and nothing else.

Embed the raw UTF-8 bytes of `args.message` unchanged (do not strip, split, or normalize
quotes/newlines), decode those exact bytes in `extract`, and print the string directly:

```python
# embed
raw = message.encode("utf-8")
payload = len(raw).to_bytes(2, "big") + raw.ljust(cap, b"\x00")
...
# extract
return payload[2:2 + n].decode("utf-8")
...
if args.cmd == "extract":
    print(extract(args.input, args.key))
```

`print(message)` writes the original text plus one trailing newline, so the internal quote
and line break survive unchanged. Verify with `cmd.stdout.strip() == message` for messages
containing quotes and newlines, and never add labels or serializers around the result.
<!-- corpus:answer:end -->
