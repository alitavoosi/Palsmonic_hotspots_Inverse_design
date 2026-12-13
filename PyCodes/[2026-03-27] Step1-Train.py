'''
    This program trains a feed-forward neural network. It takes in a geometric design (the radi of concentric spheres), and outputs the scattering spectrum. It is meant to be the first program run, to first train the weights. 
'''
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU / CUDA
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # hides TensorFlow’s “INFO” and “WARNING” messages but still shows real errors.
os.system('cls' if os.name == 'nt' else 'clear')
#import _CPU_Optimize
from _Core_Funcs import *
from _NEW_FUNCS import *
import numpy as np
import tensorflow as tf
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import time
import argparse
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RANDOM_SEED = 39
tf.random.set_seed(RANDOM_SEED)

def TrainData(rawdata_folder, matFile, type_weights, reuse_weights, save_folder, load_folder, weight_name_save, weight_name_load,
         n_batch, numEpochs, lr_rate, lr_decay, num_layers, n_hidden, percent_val, scaler_type_x, scaler_type_y, do_log):
    
    Print_history = []
    alarm = f"\nrawdata_folder={rawdata_folder}, \nmatFile={matFile}, \ntype_weights={type_weights}, \nreuse_weights={reuse_weights}, \nsave_folder={save_folder},"
    alarm += f"\nload_folder={load_folder}, \nweight_name_save={weight_name_save}, \nweight_name_load={weight_name_load}, \nn_batch={n_batch}, \nnumEpochs={numEpochs}, \nlr_rate={lr_rate},"
    alarm += f"\nlr_decay={lr_decay}, \nnum_layers={num_layers}, \nn_hidden={n_hidden}, \npercent_val={percent_val},"
    alarm += f"\nscaler_type_x={scaler_type_x}, \nscaler_type_y={scaler_type_y}, \ndo_log={do_log}\n"
    
    print(alarm)
    Print_history.append(alarm)

    train_Y_original, train_X_original, val_Y_original, val_X_original, test_Y_original, test_X_original, hist = get_data(rawdata_folder, matFile, percentTest=percent_val)
    Print_history += hist
    eps = max(1e-12, 1e-8 * np.max(train_Y_original))
    
    # Normalize train_X and train_Y.
    #train_Y, train_X, val_Y, val_X, test_Y, test_X, _, _, hist = to_scaler(train_Y_original, train_X_original, val_Y_original, val_X_original, test_Y_original, test_X_original, eps, scaler_type_x, scaler_type_y, do_log)
    train_Y, val_Y, test_Y, hist = to_log(train_Y_original, val_Y_original, test_Y_original, eps, do_log = do_log, Print_history = Print_history)
    train_X, val_X, test_X = train_X_original, val_X_original, test_X_original
    Print_history += hist
    
    # Weight initialization
    weights, biases = [], []
    x_size, y_size  = train_X.shape[1], train_Y.shape[1]
    
    if reuse_weights:
        weights, biases = load_weights(load_folder, weight_name_load, type_weights, num_layers)
    else:
        for i in range(0, num_layers):
            if i == 0:
                weights.append(init_weights((x_size, n_hidden)))
            else:
                weights.append(init_weights((n_hidden, n_hidden)))
            biases.append(init_bias(n_hidden))
        weights.append(init_weights((n_hidden, y_size)))
        biases.append(init_bias(y_size))

    # Dataset for batching
    train_dataset = tf.data.Dataset.from_tensor_slices((train_X.astype(np.float32), train_Y.astype(np.float32)))
    train_dataset = train_dataset.shuffle(buffer_size=1000).batch(n_batch)
    val_dataset = tf.data.Dataset.from_tensor_slices((val_X.astype(np.float32), val_Y.astype(np.float32))).batch(n_batch)

    # Optimizer with learning rate decay
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr_rate,
        decay_steps = max(1, int(train_X.shape[0]/n_batch)),
        decay_rate=lr_decay,
        staircase=False)
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=lr_schedule)
    
    patience = min(20, numEpochs // 20)
    best_val_loss, wait = float('inf'), 0
    epoch_info = []

    start = time.time()
    alarm = "\t\t======== Training started ========"
    print(alarm)
    Print_history.append(alarm)
    Print_history.append(f"\nStarting training with lr_rate={lr_rate}, lr_decay={lr_decay}, n_batch={n_batch}, num_layers={num_layers}, n_hidden={n_hidden}\n")
    Print_history.append(f"Training data shape: {train_X.shape}, Validation data shape: {val_X.shape}\n")
    Print_history.append(f"start time: {time.ctime()}\n ({start})\n")
    
    model_summary_history = model_summary(weights, biases, x_size, y_size)
    Print_history.append(model_summary_history)

    for curEpoch in range(numEpochs): 
        mse_list, weighted_mse_list, loss1_list, loss2_list,loss11_list, loss22_list = [], [], [], [], [], []
        
        for step, (batch_x, batch_y) in enumerate(tqdm(train_dataset, desc=f"Epoch {curEpoch+1}", leave=False, miniters=50, mininterval=30)):  # progress will be printed only every 50 batches or 30s
            with tf.GradientTape() as tape:
                yhat = forwardprop(batch_x, weights, biases, num_layers, training=True, dropout=False, dropout_rate=0.1)
                #loss = tf.reduce_mean(tf.square(batch_y - yhat))
                mse, weighted_mse, loss1, loss11, loss2, loss22, hist = penalized_mse_loss2(batch_y, yhat)
                loss = loss1
                # Add L2 penalty to the loss
                #loss = compute_l2_loss(batch_y, yhat, weights, loss1)

            grads = tape.gradient(loss, weights + biases)
            optimizer.apply_gradients(zip(grads, weights + biases))

            # Store batch metrics
            mse_list.append(mse.numpy())
            weighted_mse_list.append(weighted_mse.numpy())
            loss1_list.append(loss1.numpy())
            loss2_list.append(loss2.numpy())
            loss11_list.append(loss11.numpy())
            loss22_list.append(loss22.numpy())

        train_avg_mse = np.mean(mse_list)
        train_avg_weighted_mse = np.mean(weighted_mse_list)
        train_avg_loss1 = np.mean(loss1_list)
        train_avg_loss2 = np.mean(loss2_list)
        train_avg_loss11 = np.mean(loss11_list)
        train_avg_loss22 = np.mean(loss22_list)
        
        if curEpoch % 5 == 0 or curEpoch <= 5 or curEpoch == numEpochs-1:
            alarm =f"\tBatch-level averages ({step}):\tAvg MSE: {train_avg_mse:.6f}\tAvg Weighted MSE: {train_avg_weighted_mse:.6f}"
            print(alarm)
            Print_history.append(alarm)  
        
        # Test and validation every 10 epochs
        if curEpoch % 20 == 0 or curEpoch <= 10 or curEpoch == numEpochs-1:
            # Validation loss
            yhat_val = forwardprop(tf.convert_to_tensor(val_X, dtype=tf.float32), weights, biases, num_layers)
            #val_loss_batch = tf.reduce_sum(tf.square(val_Y - yhat_val)).numpy()
            #val_loss = val_loss_batch / val_X.shape[0]  #loss per sample
            #val_loss = tf.reduce_mean(tf.square(val_Y - yhat_val)).numpy()
            val_mse, val_weighted_mse, val_loss1, val_loss11, val_loss2, val_loss22, hist2 =  penalized_mse_loss2(val_Y, yhat_val)
            alarm =f"\tValidation loss averages:\tAvg MSE: {val_mse:.7f}\tAvg Weighted MSE: {val_weighted_mse:.7f}"
            print(alarm)
            Print_history.append(alarm)  

            #which metric to use: 
            val_loss, train_loss = val_loss1, train_avg_loss1
            alarm = f"Epoch {curEpoch+1}: \ttrain_loss={train_loss:.7f}, \tval_loss={val_loss:.7f}, \tbest_val_loss={best_val_loss:.7f}"
            print(alarm)
            Print_history.append(alarm)

            if  val_loss - best_val_loss <= 0:  # Check if validation loss improved
                alarm = f"\tdiff Val_loss = {(best_val_loss - val_loss):.2e}"
                print(alarm)
                Print_history.append(alarm)
                best_val_loss = val_loss
                best_weights = weights
                best_biases = biases
                wait = 0  # Reset counter if validation improves
            else:
                wait += 1  # Increase counter if no improvement
                alarm = f"\tPatience counter: {wait}/{patience}"
                print(alarm)
                Print_history.append(alarm)
                if wait >= patience:
                    alarm = f"\tEarly stopping at epoch {curEpoch+1}"
                    print(alarm)
                    Print_history.append(alarm)
                    break

        epoch_info.append({
            'epoch': curEpoch+1,
            'epoch_train_loss': train_loss,
            'epoch_val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'train_avg_mse': train_avg_mse,
            'train_avg_weighted_mse': train_avg_weighted_mse,
            'train_avg_loss1': train_avg_loss1,
            'train_avg_loss2': train_avg_loss2,
            'train_avg_loss11': train_avg_loss11,
            'train_avg_loss22': train_avg_loss22,
        })

    
    alarm = "======== Training finished ========"
    print(alarm)
    Print_history.append(alarm)
    alarm = f"end time: {time.ctime()}\n ({time.time()})\n"
    print(alarm)
    Print_history.append(alarm)
    alarm = f"Training finished in {time.time()-start:.2f}s, best val_loss={best_val_loss:.4f}"
    print(alarm)
    Print_history.append(alarm)
    print("======== Done ========")
    log_text = "\n ".join(Print_history)
    log_save(save_folder + weight_name_save, base_name='log.txt', log_text=log_text)
    save_weights(weights, biases, save_folder, "all", weight_name_save, num_layers)
    save_weights(best_weights, best_biases, save_folder, "best", weight_name_save, num_layers)
    save_epoch_info(epoch_info, save_folder+ weight_name_save)
    plot_training_metrics_across_epochs(save_folder, weight_name_save, epoch_info)

def plot_training_metrics_across_epochs(save_folder, weight_name_save, epoch_info): #not compelte
    import matplotlib.pyplot as plt
    
    epoch_train_loss = [info['epoch_train_loss'] for info in epoch_info]
    epoch_val_loss = [info['epoch_val_loss'] for info in epoch_info]
    best_val_loss = [info['best_val_loss'] for info in epoch_info]
    train_avg_mse = [info['train_avg_mse'] for info in epoch_info]
    train_avg_weighted_mse = [info['train_avg_weighted_mse'] for info in epoch_info]
    train_avg_loss1 = [info['train_avg_loss1'] for info in epoch_info]
    train_avg_loss2 = [info['train_avg_loss2'] for info in epoch_info]
    train_avg_loss11 = [info['train_avg_loss11'] for info in epoch_info]
    train_avg_loss22 = [info['train_avg_loss22'] for info in epoch_info]
    
    plt.figure(figsize=(8, 5))
    plt.plot(epoch_train_loss, label='Train Loss')
    plt.plot(epoch_val_loss, label='Val Loss')
    plt.plot(best_val_loss, label='Best Val Loss')
    plt.plot(train_avg_mse, label='MSE')
    plt.plot(train_avg_weighted_mse, label='Weighted MSE')
    plt.plot(train_avg_loss1, label='Loss1')
    plt.plot(train_avg_loss2, label='Loss2')
    plt.plot(train_avg_loss11, label='Loss11')
    plt.plot(train_avg_loss22, label='Loss22')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Metrics Across Epochs')
    plt.legend()
    plt.tight_layout()
    overlay_plot_file, _ = save_path_check(save_folder+weight_name_save, f"training_metrics_across_epochs.png")
    plt.savefig(overlay_plot_file, dpi=300)
    plt.close()
    print(f"training_metrics_across_epochs saved as {overlay_plot_file}")

if __name__=="__main__":
    curr_date = "2026-03-25"
    #base_file = "2026-03-23 all_matlab_1500" 
    base_file = "[2026-03-25] all_matlab_5032"
    #base_file = "all_matlab_7117"
    #base_file = "1500ta_2_circles_with_gaps_exp_finemesh_1000last"
    parser = argparse.ArgumentParser(description="Physics Net Training")
    parser.add_argument("--matFile", type=str, default=f'{base_file}.mat')
    #parser.add_argument("--rawdata_folder", type=str, default='../RawTrainData_2NPs_PygeneratedCode')
    parser.add_argument("--rawdata_folder", type=str, default='../RawTrainData_2NPs_PygeneratedCode')
    parser.add_argument("--save_folder", type=str, default=f'../[{curr_date}]_train_2NPs_{base_file}/step1_wb/')
    parser.add_argument("--load_folder", type=str, default=f'../[{curr_date}]_train_2NPs_{base_file}/step1_wb/')
    parser.add_argument("--type_weights", type=str, default='') #use in step-2: all, best
    parser.add_argument("--reuse_weights", type=str, default='False')
    parser.add_argument("--weight_name_load", type=str, default="/")
    parser.add_argument("--weight_name_save", type=str, default=f"`{curr_date}`_Run02_l2_no_dropout_no/")#01_testfolder_l2_1e8_dropout_0.2/
    parser.add_argument("--n_batch", type=int, default=32)#10, 32
    parser.add_argument("--numEpochs", type=int, default=500)
    parser.add_argument("--lr_rate", type=float, default=0.001)#
    parser.add_argument("--lr_decay", type=float, default=.99)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--n_hidden", type=int, default=100)
    parser.add_argument("--percent_val", type=float, default=.25)
    parser.add_argument("--scaler_type_x", type=str, default="none") # "StandardScaler", "MinMaxScaler", "RobustScaler"
    parser.add_argument("--scaler_type_y", type=str, default="none") # "RobustScaler"
    parser.add_argument("--do_log", type=str, default="log10") #log10. log1p, nolog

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
        'rawdata_folder': dict_args['rawdata_folder'],
        'type_weights': dict_args['type_weights'],
        'reuse_weights': dict_args['reuse_weights'],
        'save_folder': dict_args['save_folder'],
        'load_folder': dict_args['load_folder'],
        'weight_name_save': dict_args['weight_name_save'],
        'weight_name_load': dict_args['weight_name_load'],
        'n_batch': dict_args['n_batch'],
        'numEpochs': dict_args['numEpochs'],
        'lr_rate': dict_args['lr_rate'],
        'lr_decay': dict_args['lr_decay'],
        'num_layers': dict_args['num_layers'],
        'n_hidden': dict_args['n_hidden'],
        'percent_val': dict_args['percent_val'],
        'scaler_type_x': dict_args['scaler_type_x'],
        'scaler_type_y': dict_args['scaler_type_y'],
        'do_log': dict_args['do_log']
    }

    TrainData(**kwargs)