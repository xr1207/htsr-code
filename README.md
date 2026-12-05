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

Example expressions: `sin(x1)`, `x1**2 + x2`, `sin(x1) * cos(x2)`.

Each execution saves a separate Excel file in `results/` beside `train.py`, including when stopped with Ctrl+C. It contains only the target expression, the expression with the lowest MSE, its simplified form, and the MSE.
