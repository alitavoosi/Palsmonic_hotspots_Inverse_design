"""
_alireza_cpu_optimize.py
----------------------------------------------------------
CPU optimization header for TensorFlow and NumPy workloads.
Automatically configures parallel threads, logging level,
and batch-friendly defaults for high-core systems.
----------------------------------------------------------
"""

import os
import multiprocessing
import tensorflow as tf
import numpy as np

# === Auto-detect physical and logical cores ===
NUM_PHYSICAL = os.cpu_count() // 2 if os.cpu_count() else 14
NUM_THREADS = os.cpu_count() or 28

# --- User override (you can change these numbers manually) ---
NUM_PHYSICAL = 14       # your actual cores
NUM_THREADS = 28        # your total logical threads

# === Environment configuration ===
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU / CUDA
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(NUM_THREADS)
os.environ["TF_NUM_INTEROP_THREADS"] = str(NUM_PHYSICAL)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"   # suppress TensorFlow info logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"  # ensure oneDNN optimizations on

# === TensorFlow thread tuning ===
tf.config.threading.set_intra_op_parallelism_threads(NUM_THREADS)
tf.config.threading.set_inter_op_parallelism_threads(NUM_PHYSICAL)

# === Optional: make NumPy parallel-friendly ===
try:
    import mkl
    mkl.set_num_threads(NUM_THREADS)
except Exception:
    try:
        from scipy import linalg
        linalg.set_num_threads(NUM_THREADS)
    except Exception:
        pass

# === Diagnostic printout ===
print(f"🧠 CPU optimization active → {NUM_PHYSICAL} cores / {NUM_THREADS} threads")
print(f"Using {NUM_THREADS} threads ({NUM_PHYSICAL} cores) for TensorFlow CPU operations.")
print(f"🧩 oneDNN enabled: {tf.config.optimizer.get_jit()}")
print(f"🔢 TensorFlow intra-op threads: {tf.config.threading.get_intra_op_parallelism_threads()}")
print(f"🔢 TensorFlow inter-op threads: {tf.config.threading.get_inter_op_parallelism_threads()}")
print(f"🔢 NumPy threads: {NUM_THREADS}")
# End of _alireza_cpu_optimize.py

# Example: adaptive batch size suggestion
#import psutil
#ram_gb = psutil.virtual_memory().total / 1e9
#suggested_batch = int(min(5000, 250 * (ram_gb / 200)))  # scales with RAM
#print(f"💾 Suggested batch size ≈ {suggested_batch}")
#print(ram_gb)
