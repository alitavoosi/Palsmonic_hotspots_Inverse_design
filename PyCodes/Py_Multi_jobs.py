import os
from multiprocessing import Pool
import itertools
import subprocess

# ==== PARAMETERS TO SWEEP ====
scalers_x = ["MinMax", "RobustScaler", "StandardScaler"] # ["MinMax", "RobustScaler", "StandardScaler"]RobustScaler
scalers_y = ["MinMax", "RobustScaler", "StandardScaler"] #"MinMax"
logs = ["log1p" ]#log10, log1p, nolog
layers = [4]
hidden_units = [256]
n_batch = [16]
lr_rate = [0.005]

NUM_PROCESSES = 28  # adjust based on your CPU/GPU


def run_job(params):
    run_id, sx, sy, do_log, L, H, batch, lr = params
    RUN_NAME = f"Run{run_id:02d}"

    print(f"\n=== RUN {run_id} === scaler_x={sx} scaler_y={sy} do_log={do_log} L={L} H={H} n_batch={batch} lr_rate={lr} ===")

    weight_name_save = f"{RUN_NAME}_L{L}_H{H}_n_batch{batch}_lr_rate{lr}_{sx}_{sy}_log_{do_log}/"
    main_folder="../_train_dimer_1500ta/"
    #main_folder = main_folder.replace("../", "/home/dynamicnanophotonic/prj_dimer/")
    save_folder_step_1 = os.path.join(main_folder,f"step1_wb/")
    save_folder_step_2 = os.path.join(main_folder,f"step2_results/") 
    save_log_folder_name = os.path.join(main_folder,f"step_logs/")
    matFile = "1500ta_2_circles_with_gaps_exp_finemesh_1000last.mat"
    if run_id== 1:
        os.makedirs(save_log_folder_name, exist_ok=True)
    # ---------- TRAIN ----------
    cmd_train = [
        "python", "Step1-Train.py",
        "--matFile" , matFile,
        "--save_folder", save_folder_step_1,
        "--load_folder", save_folder_step_1,
        "--num_layers", str(L),
        "--scaler_type_x", sx,
        "--scaler_type_y", sy,
        "--do_log", do_log,
        "--weight_name_save", weight_name_save,
        "--weight_name_load", "",
        "--n_hidden", str(H),
        "--n_batch", str(batch),
        "--lr_rate", str(lr),
        "--numEpochs", "1000",
        "--reuse_weights", "False"
    ]

    # ---------- COMPARE ----------
    cmd_compare = [
        "python", "Step2-Compare.py",
        "--matFile" , matFile,
        "--num_layers", str(L),
        "--scaler_type_x", sx,
        "--scaler_type_y", sy,
        "--do_log", do_log,
        "--weight_name_load", weight_name_save,
        "--output_folder_train", save_folder_step_1,
        "--save_folder_results", save_folder_step_2
    ]

    def run_command(cmd, log_file):
        with open(log_file, "w") as f:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                print(line, end="")  # real-time output to console
                f.write(line)
            process.wait()
    
    run_command(cmd_train, f"{save_log_folder_name}/{RUN_NAME}_train.log")
    run_command(cmd_compare, f"{save_log_folder_name}/{RUN_NAME}_compare.log")

# ==== Generate all parameter combinations ====
all_params = list(itertools.product(scalers_x, scalers_y, logs, layers, hidden_units, n_batch, lr_rate))
all_params = [(i+1, *p) for i, p in enumerate(all_params)]

# ==== Run in parallel ====
if __name__ == "__main__":
    with Pool(processes=NUM_PROCESSES) as pool:
        pool.map(run_job, all_params)