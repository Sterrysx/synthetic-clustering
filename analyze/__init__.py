"""Analysis stages. Importing the package gives each worker one thread for BLAS/OpenMP,
NumExpr and Arrow file reading; Python runs this before any stage loads NumPy or Arrow."""
import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "ARROW_IO_THREADS")
for _var in THREAD_VARS:
    os.environ[_var] = "1"
