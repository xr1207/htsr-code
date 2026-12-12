# HTSR

Create the Conda environment on Linux with an NVIDIA GPU and a driver compatible with CUDA 12.6:

```bash
conda create -n htsr python=3.10.18 pip -y
conda activate htsr
python -m pip install numpy==2.2.6 sympy==1.14.0 openpyxl==3.1.5
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

Activate the environment and run from the code directory:

```bash
conda activate htsr
python -u train.py \
  --target 'sin(x1)' \
  --sample-min -1 \
  --sample-max 1 \
  --samples 20 \
  --max-tokens 25 \
  --device cuda:1
```

- `--target`: Target expression in quotes. Use consecutively numbered variables from `x1` to `x4`, starting with `x1`. Supported operations: `+`, `-`, `*`, `/`, `**`, `sin`, `cos`, `exp`, and `log`.
- `--sample-min`, `--sample-max`: Lower and upper bounds of the sampling range.
- `--samples`: Number of sample points.
- `--max-tokens`: Expression length limit (integer, at least 2). Prefer `25` (default) for short expressions and `50` for long expressions.
- `--device`: CUDA device, such as `cuda:0` or `cuda:1`.
- `--add-noisy`: Add Gaussian noise to target values (off by default).
- `--noisy-ratio`: Noise standard deviation relative to target RMS (default: `0.01`, or 1%). Only used with `--add-noisy`; must be positive when enabled.

Example with noise ratio `0.01` (1%):

```bash
python -u train.py --target 'sin(x1)' --device cuda:1 --add-noisy --noisy-ratio 0.01
```

