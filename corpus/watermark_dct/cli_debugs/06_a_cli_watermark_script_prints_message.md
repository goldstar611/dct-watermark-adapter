---
id: watermark_dct/cli_debugs/06_a_cli_watermark_script_prints_message
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script prints `Message embedded and saved to test.png` twice when run once. The code has:

```python
    modified_img.save(output_path)
    print(f"Message embedded and saved to {output_path}")
    print(f"Message embedded and saved to {output_path}")
```

What is wrong and what should embed/extract print?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
The `print` statement is duplicated (copy/paste generation bug). Emit it once; better, keep
`embed` quiet or print at most one short line, and make `extract` print only the recovered message:

```python
    modified_img.save(output_path)
    print(f"Message embedded and saved to {output_path}")   # once only
```

For `extract`:

```python
    print(extract(input_path, key))   # exact message, nothing else on stdout
```

Never duplicate statements in the generated file: a repeated `print` is harmless noise here but
duplicated save/logic lines are a sign of generation stutter. `extract` stdout must be exactly
the message (one trailing newline); send errors to stderr.
<!-- corpus:answer:end -->
