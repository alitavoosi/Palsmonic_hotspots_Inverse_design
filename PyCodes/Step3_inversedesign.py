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

# keep reproducibility consistent with your training file
RANDOM_SEED = 39
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

def _ensure_2d(arr):
    a = np.asarray(arr)
    return a.reshape(1, -1) if a.ndim == 1 else a

def forwarddrop_to_orig(rawdata, percent_val, RANDOM_SEED, batch_x, batch_y, scaler_x, scaler_y, weights, biases, num_layers, do_log=False):
    # Load data
    train_Y, train_X, val_Y, val_X, test_Y, test_X = get_data(rawdata, percent_val, RANDOM_SEED)
    # Normalize train_X and train_Y.
    _, _, _, _, _, _, scaler_x, scaler_y, print_hist = to_scaler(train_Y, train_X, val_Y, val_X, test_Y, test_X, scaler_x, scaler_y, do_log)
    

    yhat_val_scaled = forwardprop(tf.convert_to_tensor(batch_x.astype(np.float32)), weights, biases, num_layers).numpy()
    # Ensure 2D for inverse_transform
    yhat_val = _ensure_2d(yhat_val_scaled)
    batch_y2d   = _ensure_2d(batch_y)

    yhat_val = scaler_y.inverse_transform(yhat_val_scaled)
    y_val_orig = scaler_y.inverse_transform(batch_y2d)
    if do_log == True:
        yhat_log = scaler_y.inverse_transform(yhat_val_scaled)
        y_val_orig_log = scaler_y.inverse_transform(batch_y2d)
        eps = 1e-8
        yhat_val = 10**(yhat_log) - eps
        y_val_orig = 10**(y_val_orig_log) - eps

    # If the original input was single-sample (1D), return 1D arrays for convenience
    if np.asarray(batch_y).ndim == 1:
        return y_val_orig.flatten(), yhat_val.flatten()
    return y_val_orig, yhat_val

def top_inverse_design_successes(rawdata, percent_val, RANDOM_SEED,results, weights, biases, num_layers, scaler_x, scaler_y, do_log, save_found=True, save_folder='../'):
    # --- After optimization is complete ---
    # get best found geometry and target spectrum

    if len(results['successes']) > 0:
        successes_info_sorted = sorted(results['successes'], key=lambda x: x['best_loss'])
        top_successes = successes_info_sorted[:]
        y_target = np.asarray(successes_info_sorted[0]['target_spectrum']).ravel()
        target_spectrum = y_target.copy() #.numpy().flatten()
        best_X_tensor = tf.constant(top_successes[0]['best_X'], dtype=tf.float32)
        best_pred = forwardprop(best_X_tensor, weights, biases, num_layers).numpy().flatten()
        
        # === 1. Plot predicted vs target spectra ===
        plt.figure(figsize=(8,5))
        plt.plot(target_spectrum, label="Target Spectrum", lw=2)
        plt.plot(best_pred, label="Predicted Spectrum (Best Inverse Design)", lw=2, linestyle="--")
        plt.title(f"Inverse Design Success — Best Loss: {top_successes[0]['global_best_loss']:.4f}")
        plt.xlabel("Output index (e.g., wavelength index)")
        plt.ylabel("Amplitude / Intensity")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        file_name, _ = save_path_check(save_folder, f"Top Success-.png")
        plt.savefig(file_name, dpi=300) if save_found else None
        plt.close()

        y_target_orig, y_pred_orig = forwarddrop_to_orig(rawdata, percent_val, RANDOM_SEED,top_successes[0]['best_X'], y_target, scaler_x, scaler_y, weights, biases, num_layers, do_log)

        # === 1. Plot predicted vs target spectra ===
        plt.figure(figsize=(8,5))
        plt.plot(y_target_orig, label="Target Spectrum", lw=2)
        plt.plot(y_pred_orig, label="Predicted Spectrum (Best Inverse Design)", lw=2, linestyle="--")
        plt.title(f"Inverse Design Success — Best Loss: {top_successes[0]['global_best_loss']:.4f}")
        plt.xlabel("Output index (e.g., wavelength index)")
        plt.ylabel("Amplitude / Intensity")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        file_name, _ = save_path_check(save_folder, f"Top Success.png")
        plt.savefig(file_name, dpi=300) if save_found else None
        plt.close()

    else:
        print("No successful inverse design attempts to plot.")

        

def top_inverse_design_attempts(rawdata, percent_val, RANDOM_SEED, results, weights, biases, num_layers, scaler_x, scaler_y, do_log, save_found=True, save_folder='../'):
    attempts_info=results['attempts']
    attempts_info_sorted = sorted(attempts_info, key=lambda x: x['best_loss'])
    top_attempts = attempts_info_sorted[:5]
    
    target = np.asarray(attempts_info_sorted[0]['target_spectrum']).ravel()
    
    plt.figure(figsize=(8,5))
    plt.plot(target, label="Target", lw=3)

    for a in top_attempts:
        y_pred = forwardprop(tf.constant(a['best_X'], dtype=tf.float32), weights, biases, num_layers).numpy().flatten()
        plt.plot(y_pred, '--', label=f"Attempt {a['attempt']} (loss={a['best_loss']:.4f})")

    plt.title("Top Inverse Attempts — Target vs Predictions")
    plt.xlabel("Output index (e.g., wavelength index)")
    plt.ylabel("Amplitude / Intensity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    file_name, _ = save_path_check(save_folder, f"Top Attempts-.png")
    plt.savefig(file_name, dpi=300) if save_found else None
    plt.close()


    plt.figure(figsize=(8,5))
    plt.plot(target, label="Target", lw=3)

    for a in top_attempts:
        y_target_orig, y_pred_orig = forwarddrop_to_orig(rawdata, percent_val, RANDOM_SEED, a['best_X'], target, scaler_x, scaler_y, weights, biases, num_layers, do_log)
        plt.plot(y_pred_orig, '--', label=f"Attempt {a['attempt']} (loss={a['best_loss']:.4f})")
    
    plt.title("Top Inverse Attempts — Target vs Predictions")
    plt.xlabel("Output index (e.g., wavelength index)")
    plt.ylabel("Amplitude / Intensity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    file_name, _ = save_path_check(save_folder, f"Top Attempts.png")
    plt.savefig(file_name, dpi=300) if save_found else None
    plt.close()


def plot_loss_history(results, save_folder='../', save_found=True):
    plt.figure()
    flat_loss = np.hstack([np.ravel(x['loss_history']) for x in results['attempts']])
    #plt.semilogy(flat_loss, lw=1, color='blue', linestyle='-', marker='*', markersize=1)
    plt.semilogy(flat_loss, color='blue', alpha=0.85, linewidth=0.75)

    offset = 0
    for a in results['attempts']:
        plt.axvline(offset, color='gray', linestyle='-', linewidth=0.75, alpha=0.85)
        offset += len(a['loss_history'])

    plt.xlabel("Iteration")
    plt.ylabel("Loss (log scale)")
    #plt.grid(False)
    plt.tight_layout()
    file_name, numFile = save_path_check(save_folder, f"global_loss_history.png")
    plt.title(f"Global Loss History - Run: {numFile}")
    plt.savefig(file_name, dpi=300) if save_found else None
    plt.close()

    plt.figure()
    flat_loss = np.hstack([a['loss_history'] for a in results['attempts']])

    #flat_loss = np.hstack([np.ravel(attempts_info[-1]['global_loss_history'])])
    running_min = np.minimum.accumulate(flat_loss)
    plt.semilogy(running_min, color='red', linewidth=1.5)
    plt.title("Running Best Loss (log scale)")  
    plt.xlabel("Iteration")
    plt.ylabel("Loss (log scale)")
    plt.grid(True)
    plt.tight_layout()
    file_name, _ = save_path_check(save_folder, f"Running_Best_Loss.png")
    plt.savefig(file_name, dpi=300) if save_found else None
    plt.close()

def save_successful_X(result, target_set, save_folder, save_found):

    fname, numFile = save_path_check(save_folder+target_set, base_name=f"Inverted_X_success_{target_set}.txt")
    if save_found and len(result['successes']) > 0:
        print("\n=== Saving successful X geometries ===")
        print(f"Number of successful attempts: {len(result['successes'])}")
        print(f"\n=== successful X geometries saved to: {fname}")

        # Create file if it doesn't exist yet, with header
        if not os.path.exists(fname):
            with open(fname, 'w') as f:
                f.write("X_target\n")

        # Append this attempt's result
        with open(fname, 'a') as f:
            X_str = ", ".join([f"{float(x):6.1f}" for x in result['successes'][0]['target_geometry'].flatten()])
            f.write(f"{X_str}\n")
            f.write("X_success_values\n")
            for success in result['successes']:
                X_str = ", ".join([f"{float(x):6.1f}" for x in success['best_X'].flatten()])
                f.write(f"{X_str}\n")

    #os.makedirs(f"{save_folder}{target_set}", exist_ok=True)
    #for i, success in enumerate(successes):
    #    fname = os.path.join(f"{save_folder}{target_set}", f"inverted_X_success_{i+1}.txt")
    #    np.savetxt(fname, success['best_X'], fmt="%.6f", delimiter=",")

def post_process(result, target_set, save_folder, save_found):
    # === After all attempts have finished ===
    if len(result['successes']) > 1:
        import numpy as np
        from sklearn.cluster import KMeans
        print("\n=== Post-analysis of all successes ===")
        print(f"Total successful attempts: {len(result['successes'])} / {len(result['attempts'])}")
        print(f"Inverse design completed in {result['elapsed']:.2f}s")

        converged_attempts = [a for a in result['attempts'] if a['converged']]
        early_stopped_attempts = [a for a in result['attempts'] if a['early_stopping']]
        print(f"Total Converged attempts: {len(converged_attempts)} / {len(result['attempts'])}\n")
        print(f"Total early stopped attempts: {len(early_stopped_attempts)} / {len(result['attempts'])}\n")

        # --- Collect all best geometries and their losses ---
        X_all = np.vstack([a['best_X'] for a in result['successes']])
        losses_all = np.array([a['best_loss'] for a in result['successes']])

        # --- Normalize and cluster to find distinct solution families ---
        n_clusters = min(5, len(result['successes']))  # up to 5 clusters or less if fewer attempts
        kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init='auto').fit(X_all)
        labels = kmeans.labels_

        # --- Print summary of each cluster ---
        print(f"\nIdentified {n_clusters} design families:\n")
        for i in range(n_clusters):
            cluster_losses = losses_all[labels == i]
            cluster_X = X_all[labels == i]
            if len(cluster_losses) > 0:
                print(f"Cluster {i+1}:")
                print(f"  Mean loss = {np.mean(cluster_losses):.1f}")
                print(f"  Best loss = {np.min(cluster_losses):.1f}")
                print(f"  Members   = {len(cluster_losses)}")
                for j in range(cluster_X.shape[0]):
                    print(f"  Example geometry = {', '.join([f'{float(x):.1f}' for x in cluster_X[j]])}")
                print("-" * 60)

                # --- Compute mean & std of geometries ---
                mean_geometry = np.mean(cluster_X, axis=0)
                std_geometry  = np.std(cluster_X, axis=0)

                print(f"  Mean geometry      = {np.round(mean_geometry, 1)}")
                print(f"  Std deviation geom = {np.round(std_geometry, 1)}")
                print("-" * 60)

        # --- Optional: save cluster info for later analysis ---
        if save_found:
                fname, numFile = save_path_check(save_folder+target_set, base_name=f"Clusters_for_{target_set}.npz")
                #np.savez(fname, X_all=X_all, losses_all=losses_all, labels=labels)

        # === Save cluster analysis summary to a text file ===
        analysis_file, numFile = save_path_check(save_folder+target_set, base_name=f"Post_analysis_for_{target_set}.txt")
                
        with open(analysis_file, 'w') as f:
            f.write(f"=== Run: {numFile} - Post-analysis of all attempts ===\n\n")
            f.write(f"Inverse design completed in {result['elapsed']:.2f}s\n")
            f.write(f"Total successful attempts: {len(result['successes'])} / {len(result['attempts'])}\n")
            f.write(f"Total Converged attempts: {len(converged_attempts)} / {len(result['attempts'])}\n")
            f.write(f"Total early stopped attempts: {len(early_stopped_attempts)} / {len(result['attempts'])}\n")
            f.write(f"Identified {n_clusters} design families:\n\n")

            for i in range(n_clusters):
                cluster_losses = losses_all[labels == i]
                cluster_X = X_all[labels == i]
                if len(cluster_losses) > 0:
                    f.write(f"Cluster {i+1}:\n")
                    f.write(f"  Mean loss = {np.mean(cluster_losses):.1f}\n")
                    f.write(f"  Best loss = {np.min(cluster_losses):.1f}\n")
                    f.write(f"  Members   = {len(cluster_losses)}\n")
                    for j in range(len(cluster_X)):  # Save all examples
                        geom_str = " ".join([f"{float(x):6.1f}" for x in cluster_X[j]])
                        f.write(f"  Example geometry = [{geom_str}]\n")
                    f.write("-" * 60 + "\n")

                    # --- Compute mean & std of geometries ---
                    mean_geometry = np.mean(cluster_X, axis=0)
                    std_geometry  = np.std(cluster_X, axis=0)

                    f.write(f"  Mean geometry      = {np.round(mean_geometry, 1)}\n")
                    f.write(f"  Std deviation geom = {np.round(std_geometry, 1)}\n")
                    f.write("-" * 60 + "\n")

        print(f"\nCluster analysis summary saved to: {analysis_file}")
    
    else:
        print("Not enough attempts for clustering (need at least 2).")
      
def inverse_design_tf2(rawdata,
                       type_weights,
                       test_index,
                       output_folder_train,
                       weight_name_load,
                       num_layers,
                       percent_val,
                       lr_rate,
                       lr_decay,
                       num_attempts,
                       num_iterations,
                       scaler_type_x, scaler_type_y, do_log,
                       target_set='test',   # 'train'|'val'|'test'
                       bounds=(30.0, 70.0),
                       success_threshold=1.0,
                       save_found=False,
                       save_folder=None):
    # Load data
    train_Y, train_X, val_Y, val_X, test_Y, test_X = get_data(rawdata, percent_val, RANDOM_SEED)
    # Normalize train_X and train_Y.
    train_Y, train_X, val_Y, val_X, test_Y, test_X, scaler_x, scaler_y, print_hist = to_scaler(train_Y, train_X, val_Y, val_X, test_Y, test_X, scaler_type_x, scaler_type_y, do_log)
    
    # Select target set and target vector
    if target_set == 'train':
        dataset_X, dataset_Y = train_X, train_Y
    elif target_set == 'val':
        dataset_X, dataset_Y = val_X, val_Y
    elif target_set == 'test':
        dataset_X, dataset_Y = test_X, test_Y
    else:
        raise ValueError("target_set must be one of 'train','val','test'")

    # Basic checks
    if test_index < 0 or test_index >= dataset_Y.shape[0]:
        raise IndexError(f"test_index out of range for {target_set} (0..{dataset_Y.shape[0]-1})")

    y_target = tf.constant(dataset_Y[test_index:test_index+1].astype(np.float32))  # shape (1, y_size)
    x_target = tf.constant(dataset_X[test_index:test_index+1].astype(np.float32))  # shape (1, x_size)
    y_size = int(y_target.shape[1])
    x_size = int(dataset_X.shape[1])

    print("Selected target set:", target_set)
    print("Target index:", test_index)
    print("X input size:", x_size, "Y output size:", y_size)

    # Load pretrained weights & biases (they are returned as tf.Variable in your load_weights)
    weights, biases = load_weights(output_folder_train, weight_name_load, type_weights, num_layers)
    
    # Optimizer factory (Keras Adam)
    #epsilon is a small constant added to the denominator in the Adam optimizer’s internal update rule to prevent division by zero
    def make_optimizer2(lr_rate):
        #return keras.optimizers.Adam(learning_rate=lr, beta_2=lr_decay, epsilon=1e-7)
     return tf.keras.optimizers.AdamW(learning_rate=lr_rate, weight_decay=1e-4)
    
    def make_optimizer(lr):
        # Exponential decay per step (tweak decay_steps/decay_rate to taste)
        schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=lr,
            decay_steps=num_iterations * num_attempts, # e.g., one “epoch” worth of steps
            decay_rate=lr_decay,      # your CLI arg
            staircase=False
        )
        return tf.keras.optimizers.Adam(learning_rate=schedule, epsilon=1e-7)
    
    lower_bound, upper_bound = float(bounds[0]), float(bounds[1])

    successes = []
    attempts_info = []
    global_best_loss = np.inf
    global_best_X = None
    global_loss_history = []   
    start_time = time.time()

    for attempt in range(num_attempts):
        # --- Initialize X for this attempt ---
        exploit_prob = 0.3  # 30% of attempts exploit good previous results

        if len(attempts_info) > 0 and np.random.rand() < exploit_prob:
            # Select one of the previous good ones (weighted toward low loss)
            sorted_attempts = sorted(attempts_info, key=lambda x: x['best_loss'])
            top_k = sorted_attempts[:min(5, len(sorted_attempts))]
            chosen = np.random.choice(top_k)
            seed_X = chosen['best_X']
            X_init = seed_X + np.round(np.random.randn(*seed_X.shape) * 0.1 * (upper_bound - lower_bound), 1)
            X_init = np.clip(X_init, lower_bound, upper_bound)
        else:
            # Pure random exploration
            X_init = np.round(np.random.rand(1, x_size) * (upper_bound - lower_bound) + lower_bound, 1)

        X_var = tf.Variable(X_init, dtype=tf.float32)

        optimizer = make_optimizer2(lr_rate)
        prev_loss = np.inf
        converged = False
        early_stopping = False
        best_loss = np.inf
        best_X = X_var.numpy().copy()
        loss_history = []

        for step in range(1, num_iterations + 1):
            with tf.GradientTape() as tape:
                # forwardprop expects tf tensors and uses weights/biases lists
                yhat = forwardprop(X_var, weights, biases, num_layers)

                # data loss (MSE)
                data_loss = tf.reduce_mean(tf.square(y_target - yhat))
                
                # bound penalty to keep X within [lower_bound, upper_bound]
                below = tf.minimum(X_var, lower_bound) - lower_bound  # negative or zero
                above = tf.maximum(X_var, upper_bound) - upper_bound  # positive or zero
                bound_penalty = tf.reduce_mean(tf.square(below) + tf.square(above))

                # total loss: strong penalty for going out-of-bounds
                loss = data_loss + 1e3 * bound_penalty #* bound_penalty
                

            grads = tape.gradient(loss, [X_var])
            optimizer.apply_gradients(zip(grads, [X_var]))

            loss_val = float(loss.numpy())
            loss_history.append(loss_val)
            global_loss_history.append(loss_history)

            if loss_val < best_loss:
                best_loss = loss_val
                best_X = X_var.numpy().copy()

            if step > num_iterations // 2 and abs(best_loss-loss_val) > min(1e-2,success_threshold):
                early_stopping = True
                print(f"***Attempt {attempt+1} early stopping at step {step}, loss={loss_val:.6e}")
                break  # early_stopping  

            # logging
            if step % max(1, num_iterations // 10) == 0 or step <= 5:
                print(f"[Attempt {attempt+1}/{num_attempts}] Step {step}/{num_iterations} — loss={loss_val:.6e}")

            # early-stopping criterion for this attempt
            if step > 1:
                #if abs(prev_loss - loss_val) < 1e-8:
                if abs(prev_loss - loss_val) <= 1e-6 * max(1.0, abs(global_best_loss)):
                    converged = True
                    print(f"Attempt {attempt+1} converged at step {step}, loss={loss_val:.6e}")
                    break

            prev_loss = loss_val  
            # End of attempt     

        if np.isfinite(global_best_loss):
            #print(f"\n=== Global best result ===")
            print(f"Best loss across all attempts: {global_best_loss:.6e}")

        if global_best_X is not None:
            print("Best X geometry:", global_best_X)
                    
        if best_loss < global_best_loss:
            global_best_loss = best_loss
            global_best_X = best_X.copy()
        
        #--- ReScale
        yhat_re = scaler_y.inverse_transform(yhat) 
        y_target_re = scaler_y.inverse_transform(y_target)
        best_X_re = scaler_x.inverse_transform(best_X)
        x_target_re = scaler_x.inverse_transform(x_target)
        if global_best_X is not None:
            global_best_X_re = scaler_x.inverse_transform(global_best_X)

        if do_log == True:
            yhat_log = scaler_y.inverse_transform(yhat)
            y_target_log = scaler_y.inverse_transform(y_target)
            eps = 1e-8
            yhat_re = 10**(yhat_log) - eps
            y_target_re = 10**(y_target_log) - eps

        #######
        attempts_info.append({
            'target_spectrum': y_target,
            'target_geometry': x_target,
            'global_loss_history': global_loss_history.copy(),
            'global_best_loss': global_best_loss,
            'global_best_X': global_best_X,
            'attempt': attempt + 1,
            'best_loss': best_loss,
            'loss_history': loss_history,
            'converged': converged,
            'early_stopping': early_stopping,
            'best_X': best_X,
            'target_spectrum_re': y_target_re,
            'target_geometry_re': x_target_re,
            'global_best_X_re': global_best_X_re,
            'best_X_re': best_X_re
        })

        # consider success if best_loss below threshold
        if best_loss < success_threshold:
            print(f"Attempt {attempt+1} SUCCESS (best_loss={best_loss:.6e})")
            successes.append({
                'target_spectrum': y_target,
                'target_geometry': x_target,
                'global_loss_history': global_loss_history.copy(),
                'global_best_loss': global_best_loss,
                'global_best_X': global_best_X,
                'attempt': attempt + 1,
                'best_loss': best_loss,
                'loss_history': loss_history,
                'converged': converged,
                'early_stopping': early_stopping,
                'best_X': best_X,
                'target_spectrum_re': y_target_re,
                'target_geometry_re': x_target_re,
                'global_best_X_re': global_best_X_re,
                'best_X_re': best_X_re
                })
        else:
            print(f"Attempt {attempt+1} finished (best_loss={best_loss:.6e})")

    elapsed = time.time() - start_time
    print(f"Inverse design completed in {elapsed:.2f}s — successes: {len(successes)}/{num_attempts}")

    print(f"\n=== Global best result ===")
    print(f"Best loss across all attempts: {global_best_loss:.6e}")
    if global_best_X is not None:
        print("Best X geometry:", global_best_X)
        print("Best X geometry re:", global_best_X_re)

    return {
        'successes': successes,
        'attempts': attempts_info,
        'elapsed': elapsed
    }

if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Step 3 - Inverse Prediction")
    parser.add_argument("--rawdata", type=str, default='../RawTrainData_2NPs_PygeneratedCode')
    parser.add_argument("--save_folder", type=str, default='../_train_dimer/Inverse_Pred_')
    parser.add_argument("--output_folder_train", type=str, default='../_train_dimer/')
    parser.add_argument("--output_folder_compare_results", type=str, default='../_train_dimer/_3_folder_y_RobustScaler_TestSet/')
    parser.add_argument("--type_weights", type=str, default='all')
    parser.add_argument("--weight_name_load", type=str, default="folder_RobustScaler/")
    parser.add_argument("--lr_rate", type=float, default=0.99)
    parser.add_argument("--lr_decay", type=float, default=.99)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--percent_val", type=float, default=.2)
    parser.add_argument("--test_index", type=int, default=88, help="index of sample to target in chosen set")
    parser.add_argument("--num_iterations",type=int, default=50)
    parser.add_argument("--num_attempts", type=int, default=2)
    parser.add_argument("--success_threshold", type=float, default=1.8)
    parser.add_argument("--target_set", type=str, default="val", choices=['train','val','test'])
    parser.add_argument("--save_found", type=str, default='True', help="save successful X arrays")
    parser.add_argument("--scaler_type_x", type=str, default="MinMax")
    parser.add_argument("--scaler_type_y", type=str, default="RobustScaler") # "RobustScaler"
    parser.add_argument("--do_log", type=str, default="True")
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
        'rawdata': dict_args['rawdata'],
        'output_folder_train': dict_args['output_folder_train'],
        'type_weights': dict_args['type_weights'],
        'weight_name_load': dict_args['weight_name_load'],
        'scaler_type_x': dict_args['scaler_type_x'],
        'scaler_type_y': dict_args['scaler_type_y'],
        'do_log': dict_args['do_log'],
        'lr_rate': dict_args['lr_rate'],
        'lr_decay': dict_args['lr_decay'],
        'num_layers': dict_args['num_layers'],
        'percent_val': dict_args['percent_val'],
        'save_found': dict_args['save_found'],
        'target_set': dict_args['target_set'],
        'num_attempts': dict_args['num_attempts'],
        'test_index': dict_args['test_index'],
        'num_iterations': dict_args['num_iterations'],
        'save_folder': dict_args['save_folder'],
        'success_threshold': dict_args['success_threshold'],
    }

    # Initialize log file
    log_save(save_folder=kwargs['save_folder']+kwargs['target_set'], log_text='Inverse design log initialized.\n')
    # Run inverse design
    result = inverse_design_tf2(**kwargs)
    # Save successful X geometries
    save_successful_X(result, kwargs['target_set'], kwargs['save_folder'], kwargs['save_found'])
    # Load weights for plotting
    weights, biases = load_weights(kwargs['output_folder_train'], kwargs['weight_name_load'], kwargs['type_weights'], kwargs['num_layers'])
    # Plot top attempts
    top_inverse_design_attempts(kwargs['rawdata'], kwargs['percent_val'], RANDOM_SEED,result, weights, biases, kwargs['num_layers'], kwargs['scaler_type_x'], kwargs['scaler_type_y'], kwargs['do_log'], kwargs['save_found'], kwargs['save_folder']+kwargs['target_set'])
    top_inverse_design_successes(kwargs['rawdata'], kwargs['percent_val'], RANDOM_SEED,result, weights, biases, kwargs['num_layers'], kwargs['scaler_type_x'], kwargs['scaler_type_y'], kwargs['do_log'], kwargs['save_found'], kwargs['save_folder']+kwargs['target_set'])
    plot_loss_history(result, kwargs['save_folder']+kwargs['target_set'], kwargs['save_found'])
    
    # Post-process analysis
    post_process(result, kwargs['target_set'], kwargs['save_folder'], kwargs['save_found'])