"""Analysis stages. Importing the package gives each worker one thread for BLAS/OpenMP and
NumExpr; Python runs this before any stage loads NumPy.

ARROW_IO_THREADS is left alone: child processes inherit it, and with it set to 1 the R
arrow package hangs on read_parquet, so the preflight synthesis in checks/arm.py stalls."""
import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for _var in THREAD_VARS:
    os.environ[_var] = "1"
