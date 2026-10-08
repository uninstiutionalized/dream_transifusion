"""Disposable thread-count experiment; never use for production training.

Uses the existing synchronized profiler and disables checkpoint writes only
inside this diagnostic process. All training CLI arguments pass through.
"""
import os
import profile_sense_cfm_ascend as profiler


if __name__ == "__main__":
    print("THREAD_PROBE rank=%s configured=%s env_omp=%s env_mkl=%s" % (
        os.environ.get("RANK"), os.environ.get("CFM_DEBUG_THREADS"),
        os.environ.get("OMP_NUM_THREADS"), os.environ.get("MKL_NUM_THREADS")), flush=True)
    profiler.main()
