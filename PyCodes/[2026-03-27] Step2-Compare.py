import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU / CUDA
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # hides TensorFlow’s “INFO” and “WARNING” messages but still shows real errors.
import numpy as np
import pandas as pd
import tensorflow as tf
import time
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler

from _Core_Funcs import *
from _NEW_FUNCS import *

RANDOM_SEED = 39
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

#def main(rawdata_folder, type_weights, output_folder_train, save_folder_results, weight_name_load,
#    n_batch, numEpochs, lr_rate, lr_decay, num_layers, n_hidden, percent_val, sample_val):
def main(rawdata_folder, matFile, type_weights, output_folder_train, save_folder_results, weight_name_load,
    num_layers, percent_val, sample_val, scaler_type_x, scaler_type_y, do_log ):
    # === Prepare folders ===
    os.makedirs(output_folder_train, exist_ok=True)
    os.makedirs(save_folder_results, exist_ok=True)
    Print_history = []
    # === Load dataset ===
    alarm = f"\nLoading raw data..."
    print(alarm)
    Print_history.append(alarm)
    
    train_Y_original, train_X_original, val_Y_original, val_X_original, test_Y_original, test_X_original, print_hist = get_data(rawdata_folder, matFile, percent_val)
    Print_history.extend(print_hist)
    eps = 1e-6  #max(1e-12, 1e-8 * np.max(train_Y_original))
    alarm = f"\neps = {eps}"
    print(alarm)
    Print_history.append(alarm)

    # Normalize train_X and train_Y.
    #train_Y, train_X, val_Y, val_X, test_Y, test_X, _, _, hist = to_scaler(train_Y_original, train_X_original, val_Y_original, val_X_original, test_Y_original, test_X_original, eps, scaler_type_x, scaler_type_y, do_log)
    train_Y, val_Y, test_Y, hist = to_log(train_Y_original, val_Y_original, test_Y_original, eps, do_log = do_log, Print_history = Print_history)
    train_X, val_X, test_X = train_X_original, val_X_original, test_X_original
    Print_history += hist

    # Random Selection of Train samples to compare with prediction (if sample_val is False )
    idx= np.random.choice(train_X.shape[0], size=min(val_X.shape[0], train_X.shape[0]), replace=False)

    # Prepare from raw data to Compare with prediction
    x_set, y_set = (val_X, val_Y) if sample_val else (train_X[idx], train_Y[idx]) #if not use train values itself
    #x_set, y_set = (test_X, test_Y) if sample_val else (train_X[idx], train_Y[idx]) #if not use train values itself

    num_samples = x_set.shape[0]
    x_size = x_set.shape[1]
    y_size = y_set.shape[1]
    alarm=f"Loaded {num_samples} samples | input dim={x_size}, output dim={y_size}"
    print(alarm)
    Print_history.append(alarm)
    
    # === Load trained weights ===
    weights, biases = load_weights(output_folder_train, weight_name_load, type_weights, num_layers)
    
    model_summary_history = model_summary(weights, biases, x_size, y_size)
    Print_history.append(model_summary_history)

    # Start Forward Prediction
    alarm= "=== Forward Prediction started ===" 
    print(alarm)
    Print_history.append(alarm)
    mse_list, msle_list, rmse_list, rmse_percent_list = [], [], [], []
    all_actual, all_predicted, all_x_val_orig = [], [], []

    start_time = time.time()

    for i in tqdm(range(num_samples), desc="Processing samples", disable=True):
        batch_x = x_set[i:i + 1]
        batch_y = y_set[i:i + 1]

        # Forward pass
        #batch_x.astype(np.float32)
        yhat_val_scaled = forwardprop(tf.convert_to_tensor(batch_x.astype(np.float32)), weights, biases, num_layers).numpy()
        x_val_orig = batch_x

        if do_log == "log10":
            yhat_log = yhat_val_scaled
            y_val_orig_log = batch_y
            yhat_val = 10**(yhat_log) - eps
            y_val_orig = 10**(y_val_orig_log) - eps
        elif do_log == "log1p":
            yhat_log = yhat_val_scaled
            y_val_orig_log = batch_y
            yhat_val = np.expm1(yhat_log)
            y_val_orig = np.expm1(y_val_orig_log) 
        elif do_log == "nolog":
            yhat_val = yhat_val_scaled
            y_val_orig = batch_y
        else:
            print("log not defined")
            break            
    

        ###############################################
        # reference RMS of true spectrum
        #Percent RMSE relative to the spectrum magnitude
        rmse   = np.sqrt(np.mean((yhat_val - y_val_orig)**2))
        nrmse = rmse / (y_val_orig.max() - y_val_orig.min()) # Range-normalized (very common)
        ref_rms = np.sqrt(np.mean(y_val_orig**2))
        rmse_percent = (rmse / ref_rms) * 100
        

        alarm = f"\nSample {i+1}/{num_samples}: RMSE = {rmse:.6f} ({rmse_percent:.2f} % of reference RMS={ref_rms:.6f})"
        #print(alarm)
        #Print_history.append(alarm)
        ################################################

        from sklearn.metrics import mean_squared_error
        msle = np.mean((np.log1p(y_val_orig) - np.log1p(yhat_val))**2)
        mycost_scaled = mean_squared_error(batch_y   , yhat_val_scaled)
        mycost_org    = mean_squared_error(y_val_orig, yhat_val)

        msle_list.append(msle)
        rmse_list.append(rmse)
        rmse_percent_list.append(rmse_percent)
        mse_list.append(mycost_org)
        all_actual.append(y_val_orig.flatten())
        all_predicted.append(yhat_val.flatten())
        all_x_val_orig.append(x_val_orig.flatten())

        centers, radii = parse_circle_params(x_val_orig.flatten())
        # Compute gaps
        gaps = compute_gaps(centers, radii)
        gap_strings = [f"{g:.2f} nm" for i, j, g in gaps]
        radii_strings = [f"{r:.2f} nm" for r in np.array(radii)]

        num_good, ratio_good = count_good(y_val_orig, yhat_val, thereshold = 0.05)
        alarm = f"Per Sample {i+1} / {num_samples}: Num_good = {num_good} / {y_val_orig.shape[1]}"
        alarm += f"\tRatio_good = {ratio_good}"
        alarm += f"\tmsle = {msle}"
        alarm += "\nradii = " + ", ".join(radii_strings) #f"\nradii = {np.array2string(radii, precision=2)}"
        alarm += "\nGaps = " + ", ".join(gap_strings)

        #alarm += f"batch_x = {batch_x}" ############### x points
        
        print(alarm)
        Print_history.append(alarm)

        plt_ = (
            f"Per Sample {i+1} / {num_samples}: "
            f"MSLE = {msle:.5f}\n"
            f"Num_good = {num_good} / {y_val_orig.shape[1]} "
            f"Ratio_good = {ratio_good:.2f} "
            f"\nradii = {', '.join(radii_strings)}"
            f"\nGaps = {', '.join(gap_strings)}"
        )

        plot_circles(centers, radii, title = plt_ , save_folder=os.path.join(save_folder_results, weight_name_load, "circs"), i=i, visual="save")

        # Save individual output
        Want_OUT=False
        sample_type='Validation' if sample_val else 'Raw_Train' ################## Check this for test set
        output_folder_sample = f"test_out_{sample_type}"
        filename, _ = save_path_check(save_folder_results+weight_name_load, f"{output_folder_sample}/{sample_type}_{i}.txt")
        #os.makedirs(os.path.dirname(filename), exist_ok=True)
        if Want_OUT:
            # Save to CSV
            np.savetxt(filename,
                    #np.column_stack((batch_x, batch_y, yhat.numpy())),
                    np.column_stack((range(y_val_orig.shape[1]), y_val_orig.flatten(), yhat_val.flatten())),
                    delimiter=", ",
                    header="Wavelength_Index, Actual, Predicted",
                    comments='',
                    fmt="%.9f")  # you can adjust format
 
            df = pd.DataFrame({
                    "Wavelength_Index": range(y_val_orig.shape[1]),
                    "Actual": y_val_orig.flatten(),
                    "Predicted": yhat_val.flatten()
                })
            
            #df.to_csv(filename, index=False)
    
    # === Convert to numpy arrays ===
    rmse_array = np.array(rmse_list)
    rmse_percent_array = np.array(rmse_percent_list)
    
    msle_array = np.array(msle_list)
    mse_array = np.array(mse_list)
    all_actual = np.array(all_actual)
    all_predicted = np.array(all_predicted)
    all_x_val_orig = np.array(all_x_val_orig)
    ####################################################
    num_good, ratio_good = count_good(all_actual.flatten(), all_predicted.flatten(), thereshold = 0.1)
    alarm = f"Metric =''\tNum_good = {num_good} / {all_predicted.shape[0]*all_predicted.shape[1]}"
    alarm += f"\tRatio_good = {ratio_good}"
    print(alarm)
    Print_history.append(alarm)

    num_good, ratio_good = count_good(all_actual, all_predicted, thereshold = 0.1, E_option = "L2")
    alarm = f"L2\tNum_good = {num_good} / {all_predicted.shape[0]*all_predicted.shape[1]}"
    alarm += f"\tRatio_good = {ratio_good}"
    print(alarm)
    Print_history.append(alarm)

    num_good, ratio_good = count_good(all_actual, all_predicted, thereshold = 0.1 , E_option = "MAE")
    alarm = f"MAE\tNum_good = {num_good} / {all_predicted.shape[0]*all_predicted.shape[1]}"
    alarm += f"\tRatio_good = {ratio_good}"
    print(alarm)
    Print_history.append(alarm)

    num_good, ratio_good = count_good(all_actual, all_predicted, thereshold = 0.1, E_option = "N_MAE")
    alarm = f"N_MAE\tNum_good = {num_good} / {all_predicted.shape[0]*all_predicted.shape[1]}"
    alarm += f"\tRatio_good = {ratio_good}"
    print(alarm)
    Print_history.append(alarm)
    ####################################################

    duration = time.time() - start_time
    alarm = f"== Completed {num_samples} samples in {duration:.2f} s =="
    print(alarm)
    Print_history.append(alarm)
    
    #Functions
    log_text = "\n ".join(Print_history)
    
    log_save(save_folder_results + weight_name_load, base_name='log.txt', log_text=log_text)
    plot_regression_quality_by_mse(num_samples, mse_array, all_actual, all_predicted,all_x_val_orig, sample_type, save_folder_results, weight_name_load)
    plot_actual_predicted_regression_qulity (num_samples, all_actual, all_predicted, all_x_val_orig, sample_type, save_folder_results, weight_name_load, replace=False)
    plot_actual_predicted_regression_qulity (num_samples, all_actual, all_predicted, all_x_val_orig, sample_type, save_folder_results, weight_name_load, replace=True)
    
    save_mse_rmse_array(save_folder_results+weight_name_load, mse_array,  sample_type, "MSE")
    save_mse_rmse_array(save_folder_results+weight_name_load, mse_array,  sample_type, "MSLE")
    save_mse_rmse_array(save_folder_results+weight_name_load, rmse_array, sample_type, "RMSE")
    save_mse_rmse_array(save_folder_results+weight_name_load, rmse_percent_array, sample_type, "RMSE_percent")
    
    plot_mse_rmse(save_folder_results+weight_name_load, mse_array,sample_type, type="MSE")
    plot_mse_rmse(save_folder_results+weight_name_load, msle_array,sample_type, type="MSLE")
    #plot_mse_rmse(save_folder_results+weight_name_load, mse_array[sort_idx(mse_array)],sample_type, type="MSE_sorted")
    plot_mse_rmse(save_folder_results+weight_name_load, rmse_array,sample_type, type="RMSE")
    plot_mse_rmse(save_folder_results+weight_name_load, rmse_percent_array,sample_type, type="RMSE_percent")
    

def sort_idx(arr):
    sorted_idx = np.argsort(arr)      # ascending order
    sorted_idx_desc = sorted_idx[::-1]
    #sorted_arr_asce = arr[sorted_idx]      # sorted mse values from low to high
    #sorted_arr_desc = arr[sorted_idx_desc]
    # top worst samples
    #worst_idx = sorted_idx[-K:]
    #best_idx  = sorted_idx[:K]
    return sorted_idx_desc

def plot_regression_quality_by_mse(num_samples, mse_arr, all_actual, all_predicted, all_x_val_orig, sample_type, save_folder_results, weight_name_load):
    sorted_idx = np.argsort(mse_arr)[::-1]      # descending order
    for idx in range(min(5, num_samples)):
        regression_qulity_plot(sorted_idx[idx], all_actual, all_predicted, all_x_val_orig, sample_type, save_folder_results, weight_name_load, plt_name=f"worst_mse_rank{idx+1}")
        
    plt.figure(figsize=(12, 6))
    plt_name = "worst_"
    for idx in range(min(5, num_samples)):    
        plt.plot(all_actual[sorted_idx[idx]], label=f"Actual {sorted_idx[idx]}\n"+ np.array2string(all_x_val_orig[idx].flatten(), precision=2), alpha=0.7)
        plt.plot(all_predicted[sorted_idx[idx]], '--', label=f"Predicted {sorted_idx[idx]}", alpha=0.7)
    plt.xlabel("Output dimension")
    plt.ylabel("Value")
    plt.title(f"Actual vs Predicted Spectra ({plt_name} Samples) {sample_type}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    overlay_plot_file, _ = save_path_check(save_folder_results+weight_name_load, f"{plt_name}actual_vs_predicted_{sample_type}.png")
    plt.savefig(overlay_plot_file, dpi=300)
    plt.close()
    print(f"overlay plot saved as {overlay_plot_file}")

# === Save overall MSE results ===
def save_mse_rmse_array (save_folder_results, array,sample_type, type="MSE"):
    file, _ = save_path_check(save_folder_results, f"{type}_per_sample_{sample_type}.txt")
    np.savetxt(file, array, fmt="%.6e")
    print(f"MSE values saved to {file}")

# === Plot MSE trend ===
def plot_mse_rmse(save_folder_results, array, sample_type, type="MSE"):
    plt.figure(figsize=(8, 5))
    plt.plot(array, label=f"{type} per sample {sample_type}", linewidth=1.5)
    plt.xlabel("Sample index")
    plt.ylabel(f"{type}")
    plt.title("Prediction Error per Spectrum")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plot_file, _ = save_path_check(save_folder_results, f"{type}_plot_{sample_type}.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"Plot saved as {plot_file}")

# === Optional: plot a few actual vs predicted spectra ===
def plot_actual_predicted_regression_qulity (num_samples, all_actual, all_predicted, all_x_val_orig, sample_type, save_folder_results, weight_name_load, replace=False):
    plt.figure(figsize=(14, 8))
    plt_name = "Random_" if replace else ""
    for idx in np.random.choice(num_samples, size=min(10, num_samples), replace=replace):
        regression_qulity_plot(idx, all_actual, all_predicted, all_x_val_orig, sample_type, save_folder_results, weight_name_load, plt_name)
        plt.plot(all_actual[idx], label=f"Actual {idx}\n"+ np.array2string(all_x_val_orig[idx].flatten(), precision=2), alpha=0.7)
        plt.plot(all_predicted[idx], '--', label=f"Predicted {idx}", alpha=0.7)
    plt.xlabel("Output dimension")
    plt.ylabel("Value")
    plt.title(f"Actual vs Predicted Spectra (Random Samples) {sample_type}")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    overlay_plot_file, _ = save_path_check(save_folder_results+weight_name_load, f"{plt_name}actual_vs_predicted_{sample_type}.png")
    plt.savefig(overlay_plot_file, dpi=300)
    plt.close()
    print(f"overlay plot saved as {overlay_plot_file}")

# === Scatter plot: Predicted vs Real (good for regression quality) ===
def regression_qulity_plot(idx, all_actual, all_predicted, all_x_val_orig, sample_type, save_folder_results, weight_name_load, plt_name=""):
    plt.figure(figsize=(7,7))
    plt.scatter(all_actual[idx], all_predicted[idx], s=10, alpha=0.7, label="Predicted points")
    # diagonal perfect-match line
    min_val = min(all_actual[idx].min(), all_predicted[idx].min())
    max_val = max(all_actual[idx].max(), all_predicted[idx].max())

    plt.plot([min_val, max_val], [min_val, max_val], label="Perfect prediction line", color='red', linewidth=2)
    plt.xlabel(r"Actual points - Cross Section ($\mathrm{nm}^2$)")
    plt.ylabel(r"Predicted points - Cross Section ($\mathrm{nm}^2$)")
    plt.title(f"Scatter plot: ({plt_name} in {sample_type}-{idx} - regression quality)\nFeatures (x1, y1, x2, y2,..., r1, r2, ..., rn):\n"+ np.array2string(all_x_val_orig[idx].flatten(), precision=2))
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plot_file, _ = save_path_check(save_folder_results+weight_name_load, f"{plt_name}_in_{sample_type}_{idx}_regression_quality.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"Plot saved as {plot_file}")

def count_good(y_true, y_pred, thereshold = 0.05, E_option = ""):

    if E_option == "":
        ### metric is: % of samples with error < threshold
        #good = np.abs(y_true - y_pred) < thereshold * np.abs(y_true)
        #num_good = np.sum(good)
        #ratio_good = np.mean(good)
        E = np.abs(y_true - y_pred)  / np.abs(y_true)
        
    elif E_option =='L2':
        #(A) Relative L2 error (very common in physics), scale-invariant, very important if amplitudes vary
        E= np.abs(y_pred-y_true)**2/np.abs(y_true)**2
        # Relative L2 error per spectrum
        E_a = np.linalg.norm(y_true - y_pred, axis=1) / np.linalg.norm(y_true, axis=1)
        good_a = E_a < thereshold
        num_good_a = np.sum(good_a)
        ratio_good_a = np.mean(good_a)

        print("Mean error:", np.mean(E_a))
        print("Good spectra:", num_good_a)
        print("Ratio good:", ratio_good_a)

    elif E_option =='MAE':
        #B Mean absolute error per spectrum
        E = (1/y_true.shape[1])*(np.sum(np.abs(y_true-y_pred)))    

    elif E_option =='N_MAE':
        #C Normalized MAE  
        E= np.sum(np.abs(y_pred-y_true))/np.sum(np.abs(y_true)) 
    
    good = E < thereshold
    num_good = np.sum(good)
    ratio_good = np.mean(good)

    return num_good, ratio_good 

def plot_circs(x_val_orig, y_val_orig, ):
    """""
    centers, radii = parse_circle_params(x_val_orig.flatten())
    # Compute gaps
    gaps = compute_gaps(centers, radii)
    gap_strings = [f"{g:.2f} nm" for i, j, g in gaps]
    radii_strings = [f"{r:.2f} nm" for r in np.array(radii)]
    plt_ = (
    f"Per Sample {i+1} / {num_samples}: "
    f"MSLE = {msle:.5f}\n"
    f"Num_good = {num_good} / {y_val_orig.shape[1]} "
    f"Ratio_good = {ratio_good:.2f} "
    f"\nradii = {', '.join(radii_strings)}"
    f"\nGaps = {', '.join(gap_strings)}"
    )

    plot_circles(centers, radii, title = plt_ , save_folder=os.path.join(save_folder_results, weight_name_load, "circs"), i=i, visual="save")
    """


if __name__ == "__main__":

    curr_date = "2026-03-25"
    #base_file = "2026-03-23 all_matlab_1500" 
    base_file = "[2026-03-25] all_matlab_5032"
    parser = argparse.ArgumentParser(description="Physics Net step 2")
    parser.add_argument("--matFile", type=str, default=f'{base_file}.mat')
    parser.add_argument("--rawdata_folder", type=str, default="../RawTrainData_2NPs_PygeneratedCode")
    parser.add_argument("--save_folder_results", type=str, default=f'../[{curr_date}]_train_2NPs_{base_file}/step2_results/')
    parser.add_argument("--output_folder_train", type=str, default=f'../[{curr_date}]_train_2NPs_{base_file}/step1_wb/')
    parser.add_argument("--type_weights", type=str, default='all')
    parser.add_argument("--weight_name_load", type=str, default=f"{curr_date}_Run02_l2_no_dropout_no/") #testfolder3 L3_H128_n_batch64_lr_rate0.005_MinMax_StandardScaler_log_True/
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--percent_val", type=float, default=.25)
    parser.add_argument("--sample_val", type=str, default='True', help="If set, use validation set; else use training set")   
    parser.add_argument("--scaler_type_x", type=str, default="none") # "RobustScaler", "StandardScaler", "MinMaxScaler", "none"
    parser.add_argument("--scaler_type_y", type=str, default="none") # "RobustScaler"
    parser.add_argument("--do_log", type=str, default="log10") # "log10", "log1p", "nolog"

    args = parser.parse_args()
    dict_args = vars(args)
    for key, value in dict_args.items():
        # Convert string "True"/"False" to actual booleans
        if value == "False":
            dict_args[key] = False
        elif value == "True":
            dict_args[key] = True

        # Replace "../" with your desired path prefix
        if isinstance(value, str) and "../" in value:
            dict_args[key] = value.replace("../", "/home/dynamicnanophotonic/prj_dimer/")

    kwargs = {  
        'matFile': dict_args['matFile'],
        'sample_val': dict_args['sample_val'],
        'save_folder_results':dict_args['save_folder_results'],
        'rawdata_folder': dict_args['rawdata_folder'],
        'type_weights': dict_args['type_weights'],
        'output_folder_train': dict_args['output_folder_train'],
        'weight_name_load': dict_args['weight_name_load'],
        'scaler_type_x': dict_args['scaler_type_x'],
        'scaler_type_y': dict_args['scaler_type_y'],
        'do_log': dict_args['do_log'],
        'num_layers': dict_args['num_layers'],
        'percent_val': dict_args['percent_val']
    }
    
    main(**kwargs)