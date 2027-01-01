# Sol-Attn2

`csrc/` holds the SM120a kernels of Sol-Attn2 (`techniques/sparse_backends/sol_attn2/sm120`) from
[NVlabs/Sana](https://github.com/NVlabs/Sana), branch `sol-engine`, commit
`03bd0029455e1295cd9055352c7ea67bc2adfb9d`, unchanged. Copyright NVIDIA, Apache License 2.0 (see `LICENSE`).

`__init__.py` was written for this pack. Its buffer sizes and routing statistics follow the package's `api.py`; the
build, and the way the share of skipped blocks is set, are its own.

Paper: Sol-Attn2, Unifying Attention Sparsification and Quantization for Efficient Video Generation,
[arXiv:2612.45446](https://arxiv.org/abs/2612.45446).
