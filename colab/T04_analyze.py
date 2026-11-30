"""T04 - GPU compatibility Analyzer + liet ke tensor >4D / batch != 1.
Can tensorflow:  py -3.13 colab/T04_analyze.py models/vlunet_256_fp32.tflite models/clip_encoder_fp32.tflite
"""
import contextlib
import io
import re
import sys
from collections import Counter

import tensorflow as tf

for path in sys.argv[1:]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tf.lite.experimental.Analyzer.analyze(model_path=path, gpu_compatibility=True)
    text = buf.getvalue()
    ops = Counter(re.findall(r"Op#\d+ ([A-Z0-9_]+)\(", text))
    warn = Counter(re.sub(r"(Op#\d+|at \d+|#\d+)", "", w).strip()
                   for w in re.findall(r"GPU COMPATIBILITY WARNING:\s*(.*)", text))
    it = tf.lite.Interpreter(model_path=path, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    shapes = [t["shape"] for t in it.get_tensor_details()]
    print(f"== {path}: {sum(ops.values())} op")
    print("op:", dict(ops.most_common()))
    print("tensor >4D:", sum(len(s) > 4 for s in shapes), "| 4D batch!=1:", sum(len(s) == 4 and s[0] != 1 for s in shapes))
    print("warning:", sum(warn.values()), "dong" if warn else "(khong co)")
    for msg, n in warn.most_common(15):
        print(f"  {n}x {msg[:230]}")
    if "Your model looks compatibile" in text or "Your model looks compatible" in text:
        print("Analyzer: model looks compatible with GPU delegate")
