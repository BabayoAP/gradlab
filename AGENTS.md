# Agent notes for gradlab

- Library code lives in `src/gradlab/`; keep it NumPy-only (no torch, no sklearn).
- Every new Tensor op needs a gradcheck case in `tests/test_tensor.py`.
- Run `pytest -q` before committing; examples must keep running.
- Commit as the repo owner; add no AI co-author or "generated with" lines anywhere.
