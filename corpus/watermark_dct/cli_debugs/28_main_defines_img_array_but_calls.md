---
id: watermark_dct/cli_debugs/28_main_defines_img_array_but_calls
category: cli_debug
domain: watermark_dct
split: train
tags:
- cli_debug
origin: manual-curation
validation: static
---

<!-- corpus:prompt:start -->
A CLI watermark script compiles and exits without a traceback, but `extract` reports:

```
$ python3 watermark_v7.py extract --input v7.png --output message.txt
Error extracting message: name 'image_array' is not defined
```

In `__main__` the script loads `img_array = np.array(img)`, passes `img_array` to `embed(img_array, ...)` in the embed branch, but the extract branch calls `extract(image_array, args.key)`. What is the bug and how should it be fixed?
<!-- corpus:prompt:end -->

<!-- corpus:answer:start -->
`image_array` is never defined in the `__main__` block; the variable there is named `img_array`. Function parameter names (`embed(image_array, ...)`, `extract(image_array, ...)`) are local to those functions and do not create variables in `__main__`. The extract branch therefore raises `NameError: name 'image_array' is not defined`.

Use one consistent variable name in `__main__` and every call site:

```python
img = Image.open(args.input).convert("RGB")
img_array = np.array(img)

if args.command == "embed":
    result = embed_message(img_array, args.message, args.key)
    Image.fromarray(result).save(args.output, format="PNG")
elif args.command == "extract":
    print(extract_message(img_array, args.key))
```

Check for the same wrong name everywhere in the branch before claiming success; `py_compile` catches syntax errors but not undefined names, so run the actual extract command too. Also, catching this exception and printing it with exit 0 hides the bug; remove the broad catch or send errors to stderr with a nonzero exit.

Note: fixing the variable name alone still leaves the simplified/non-working `extract()`; it must decode the embedded QIM payload and return the exact message.
<!-- corpus:answer:end -->
