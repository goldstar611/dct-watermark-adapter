---
id: watermark_dct/cli_debugs/27_extract_prints_none
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
After passing `--output` just to satisfy its parser, the CLI runs:

```
$ python3 watermark_v7.py extract --input v7.png --output message.txt
None
```

Its main branch is `elif args.mode == 'extract': print(args.message)`, and its `extract()` function ends with `return message` even though no `message` variable is assigned. Why does it print `None`, and how should extraction be wired up?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`print(args.message)` prints the optional `--message` argument from the command line, which is `None` when you run `extract`; the script never calls its extraction function. The function is also incomplete: it reconstructs the image but never decodes a payload, and `return message` references an undefined variable (`NameError` if called).

Call the extractor and return the decoded string:

```python
def extract_message(img_array, key):
    # extract QIM bits from luma blocks, majority-vote, pack bytes:
    data = np.packbits(extracted_bits).tobytes()
    n = int.from_bytes(data[:2], "big")       # 2-byte UTF-8 length header
    if n > len(data) - 2:
        raise ValueError("invalid watermark payload")
    return data[2:2 + n].decode("utf-8")

if args.command == "extract":
    message = extract_message(img_array, args.key)
    print(message)                             # only the decoded message
```

Also make `embed` actually store the message bytes/bits (length header + QIM) so extraction has data to recover; merely changing a DC coefficient by `key % 256` does not encode the message. `extract` must take only `--input` and optional `--key`, print exactly the recovered message, and never print `None` or labels.
<!-- corpus:answer:end -->
