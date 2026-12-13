import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

def forwardprop(X, weights, biases, num_layers, training=False, dropout=False, dropout_rate=0.1):
    """ Forward propagation """
    htemp = None
    for i in range(0, num_layers):
        if i == 0:
            htemp = tf.nn.relu(tf.add(tf.matmul(X, weights[i]), biases[i]))
        else:
            htemp = tf.nn.relu(tf.add(tf.matmul(htemp, weights[i]), biases[i]))
        
        # Apply dropout if enabled
        if dropout and i < num_layers-1:  # Usually not on output layer
            htemp = tf.nn.dropout(htemp, rate=dropout_rate) if training else htemp

    yval = tf.add(tf.matmul(htemp, weights[-1]), biases[-1])
    return yval

def to_scaler(train_Y, train_X, val_Y, val_X, test_Y, test_X, eps, scaler_type_x = None , scaler_type_y = None, do_log = "False", Print_history = None):
    
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    scaler_map = {
        "MinMax": MinMaxScaler,
        "RobustScaler": RobustScaler,
        "StandardScaler": StandardScaler
    }

    scaler_x = scaler_map.get(scaler_type_x, None)
    scaler_x = scaler_x() if scaler_x else None

    scaler_y = scaler_map.get(scaler_type_y, None)
    scaler_y = scaler_y() if scaler_y else None

    if do_log == "log10": 
        # 2) Robust scaling (column-wise: per wavelength) # uses median and IQR
        eps_train = eps #1e-6 * np.max(train_Y, axis=1, keepdims=True)
        eps_val   = eps #1e-6 * np.max(val_Y,   axis=1, keepdims=True)
        eps_test  = eps #1e-6 * np.max(test_Y,  axis=1, keepdims=True)

        train_Y_log = np.log10(train_Y + eps_train)
        val_Y_log   = np.log10(val_Y   + eps_val)
        test_Y_log  = np.log10(test_Y  + eps_test)
        #scaler_y = RobustScaler()    # 2) Robust scaling (column-wise: per wavelength) # uses median and IQR
        train_Y_scaled = scaler_y.fit_transform(train_Y_log)
        val_Y_scaled   = scaler_y.transform(val_Y_log)
        test_Y_scaled   = scaler_y.transform(test_Y_log)
    elif do_log == "log1p":
        # 1) log1p transform (safe for zero)
        train_Y_t = np.log1p(train_Y)
        val_Y_t   = np.log1p(val_Y)
        test_Y_t  = np.log1p(test_Y)

        # 2) Scale AFTER log transform
        train_Y_scaled = scaler_y.fit_transform(train_Y_t)
        val_Y_scaled   = scaler_y.transform(val_Y_t)
        test_Y_scaled  = scaler_y.transform(test_Y_t)        
    elif do_log == "nolog":
        train_Y_scaled  = scaler_y.fit_transform(train_Y)
        val_Y_scaled    = scaler_y.transform(val_Y)
        test_Y_scaled   = scaler_y.transform(test_Y)
    else:
        print("log not defined")
    
    # 3) Transform
    train_X_scaled  = scaler_x.fit_transform(train_X)
    val_X_scaled    = scaler_x.transform(val_X)
    test_X_scaled   = scaler_x.transform(test_X)

    alarm = f"\nScaler_X={scaler_type_x}, Scaler_y={scaler_type_y}, do_log={do_log}"
    alarm += f"\ntrain_X.min={train_X_scaled.min()}, train_X.max={train_X_scaled.max()}"
    alarm += f"\ntrain_Y.min={train_Y_scaled.min()}, train_Y.max={train_Y_scaled.max()}"

    print(alarm)
    if Print_history is None:
        Print_history = []
    Print_history.append(alarm)

    return train_Y_scaled, train_X_scaled, val_Y_scaled, val_X_scaled, test_Y_scaled, test_X_scaled, scaler_x, scaler_y, Print_history

def load_mat_data(fpath, matFile):
    from scipy.io import loadmat
    fpath = f"{fpath}/{matFile}"
    A, B, C, D, E = [], [], [], [], []
    data = loadmat(fpath)
    A= data['A']
    B = data['B']
    C = data['C']
    D = data['D']
    E = data['E']
    
    #myspects = data['myspects']
    #values   = data['values']
    return D, C, B, E, A 

def load_mat_data2(fpath , matFile , n = 2):
    from hdf5storage import loadmat
    A, B, C, D, E = [], [], [], [], []
    for i in range(1,n):
        #fpath = f"{fpath}/{i}/{i}_Lumerical_data.mat"
        fpath = f"{fpath}/{matFile}"
        data = loadmat(fpath)
        names = ['final_lambda', 'final_abs', 'final_scat', 'final_points', 'final_plot_legends']
        
        Y = data['final_scat']
        X = data['final_points']
        
        # Extract MATLAB variables
        final_lambda = data['final_lambda']
        A.append(final_lambda)
        final_abs = data['final_abs']
        B.append(final_abs)
        final_points = data['final_points']
        D.append(final_points)
        final_plot_legends= data['final_plot_legends']
        # Legends (convert to Python strings)
        legends = [f"{i} " + safe_to_str(s) for s in np.atleast_1d(final_plot_legends).flatten()]
        E.append(legends)
        final_scat = data['final_scat']     # shape: (samples_i, N_features)
        C.append(final_scat)

    # after all files:
    #Y = data['final_scat'] #myspects = data['myspects']
    #X = data['final_points'] #values   = data['values']
        
    #print(type(A), type(B), type(C), type(D), type(E))
    # Convert all lists of arrays into single 2D arrays
    A = np.vstack(A) #final_lambda  # shape: (total_samples, num_features)
    B = np.vstack(B) #final_abs
    C = np.vstack(C) #final_scat Y
    D = np.vstack(D) #final_points X
    E_flat = [item for sublist in E for item in sublist]  # flatten list of lists  #legends
    # Check shapes
    #print("A shape:", A.shape)
    #print("B shape:", B.shape)
    #print("C shape:", C.shape)
    #print("D shape:", D.shape)

    #print("Number of legends:", len(E_flat))
    #print("First 5 legends:", E_flat[:5])
    return D*1e9, C, A, B, E_flat
# Example: convert final_plot_legends to Python list of strings robustly
def safe_to_str(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (bytes, bytearray, np.bytes_)):
        return x.decode('utf-8', errors='ignore')
    # numpy scalar or 1-element array
    arr = np.asarray(x)
    if arr.size == 1:
        v = arr.flatten()[0]
        if isinstance(v, (bytes, np.bytes_)):
            return v.decode('utf-8', 'ignore')
        return str(v)
    # iterable of elements
    try:
        return [safe_to_str(el) for el in arr.flatten()]
    except Exception:
        return str(x)

def penalized_mse_loss(y_true, y_pred, alpha=0.15, beta=0.05, beta_w = 2):
    hist = []
    max_y = tf.reduce_max(tf.abs(y_true), axis=1, keepdims=True) + 1e-8  # جلوگیری از تقسیم بر صفر
    weights = 1.0 + beta_w * y_true / max_y
    weights = tf.nn.relu(weights)  # همه مقادیر منفی صفر می‌شوند
    weights = tf.cast(weights, tf.float32)
    #weights = tf.clip_by_value(weights, 0.1 , 3.0)

    hist+=f"\ny_true: max(y_true)={tf.reduce_max(y_true)}, min(y_true)={tf.reduce_min(y_true)}, dtype={y_true.dtype}"
    hist+=f"\ny_pred:max(y_pred)= {tf.reduce_max(y_pred)}, min(y_pred)={tf.reduce_min(y_pred)}, dtype={y_pred.dtype}"
    hist+=f"\nweights:max(weights)={tf.reduce_max(weights)}, min(weights)={tf.reduce_min(weights)}, dtype={weights.dtype}"

    mse = tf.reduce_mean(tf.square(y_true - y_pred))
    weighted_mse = tf.reduce_mean(weights *tf.square(y_true - y_pred))
    
    dy_true = y_true[:, 1:] - y_true[:, :-1]
    dy_pred = y_pred[:, 1:] - y_pred[:, :-1]
    grad_mse = tf.reduce_mean(tf.square(dy_true - dy_pred))
    loss1 = weighted_mse + alpha * grad_mse

    d2y_true = dy_true[:, 1:] - dy_true[:, :-1]
    d2y_pred = dy_pred[:, 1:] - dy_pred[:, :-1]
    curv_loss = tf.reduce_mean(tf.square(d2y_true - d2y_pred))
    loss2 = weighted_mse + alpha*grad_mse + beta*curv_loss 
    hist+=f"\nmse={mse} , weighted_mse={weighted_mse}"
    hist+=f"\nloss1 (weighted_mse + alpha * grad_mse) ={loss1} , loss2(weighted_mse + alpha*grad_mse + beta*curv_loss)={loss2}"

    return mse, weighted_mse, loss1, loss2, hist

def compute_l2_loss(y_true, y_pred, weights, mse_loss, l2_lambda=1e-8): # Weight decay is usually applied as L2 regularization in the loss function
    l2_loss = tf.add_n([tf.nn.l2_loss(w) for w in weights])  # sum of L2 of all weights
    total_loss = mse_loss + l2_lambda * l2_loss
    return total_loss

def idx_peaks_check(y_true, y_pred):
    idxpeak_true = tf.argmax(y_true, axis=1)
    idxpeak_pred = tf.argmax(y_pred, axis=1)
    peak_shift = tf.abs(idxpeak_true - idxpeak_pred)

    hist = f"Mean peak shift:, {tf.reduce_mean(peak_shift).numpy()}"
    hist += f"Max peak shift:, {tf.reduce_max(peak_shift).numpy()}"
    hist += f"≤2 bins accuracy:, {tf.reduce_mean(tf.cast(peak_shift <= 2, tf.float32)).numpy()}"
    print (hist)
    return hist

def get_data(data, matFile, percentTest=.2, random_state=42, Printhistory = None):
    train_X, train_Y, _, _, _= load_mat_data(data, matFile)
    alarm =f"\nRaw_XY shapes: {train_X.shape}, {train_Y.shape}"

    X_train, X_test, y_train, y_test = train_test_split(train_X, train_Y, test_size=percentTest, random_state=random_state)
    X_test, X_val, y_test, y_val = train_test_split(X_test, y_test, test_size=0.5, random_state=random_state)

    alarm +=f"\nTrain shapes: {X_train.shape}, {y_train.shape}"
    alarm +=f"\nTest shapes: {X_test.shape}, {y_test.shape}"
    alarm +=f"\nVal shapes: {X_val.shape}, {y_val.shape}"
    print(alarm)
    if Printhistory is None:
        Printhistory = []
    Printhistory.append(alarm)

    return y_train, X_train, y_val, X_val, y_test, X_test,Printhistory

def init_weights(shape):
    return tf.Variable(tf.random.normal(shape, stddev=.1))

def init_bias(shape):
    return tf.Variable(tf.random.normal([shape], stddev=.1))

def save_weights(weights, biases, save_folder, type_weights, weight_name_save, num_layers):
    print("Saveing weights ... "+"\n")
    os.makedirs(save_folder, exist_ok=True)
    
    for i in range(0, num_layers+1):

        file_name=os.path.join(save_folder, weight_name_save, f"w_{i}_n_{type_weights}.txt")
        mode=prepare_output_file(file_name)
        with open(file_name, mode) as f:
            np.savetxt(f, weights[i].numpy(), delimiter=',')

        file_name=os.path.join(save_folder, weight_name_save, f"b_{i}_n_{type_weights}.txt")
        mode=prepare_output_file(file_name)
        with open(file_name, mode) as f:
            np.savetxt(f, biases[i].numpy(), delimiter=',')
    return

def prepare_output_file(file_name):
    import os
    os.makedirs(os.path.dirname(file_name), exist_ok=True)
    if not os.path.exists(file_name):
        print(f"File not found — creating new one. {file_name}")
        mode = 'w'   # create new file
    else:
        print(f"File exists — overwriting. {file_name}")
        mode = 'w'   # same mode, but you could also choose 'a' to append instead
        
    return mode

def load_weights(load_folder, weight_load_name, type_weights, num_layers):
    print("loading weights ... "+"\n")
    weights = []
    biases = []
    for i in range(0, num_layers+1):
        wfile_name=os.path.join(load_folder, weight_load_name, f"w_{i}_n_{type_weights}.txt")
        bfile_name=os.path.join(load_folder, weight_load_name, f"b_{i}_n_{type_weights}.txt")
        weight_i = np.loadtxt(wfile_name, delimiter=',')
        weights.append(tf.Variable(weight_i, dtype=tf.float32))
        bias_i = np.loadtxt(bfile_name, delimiter=',')
        biases.append(tf.Variable(bias_i, dtype=tf.float32))
    print("weights shapes:", [w.shape for w in weights])
    print("biases shapes:", [b.shape for b in biases])

    return weights, biases

def padded_array(combined_Y):
        maxi_layers = max(arr.shape[1] for arr in combined_Y)
        combined_Y_padded = []
        for i, arr in enumerate(combined_Y):
            print(i, arr.shape)
            pad_width = maxi_layers - arr.shape[1]
            if pad_width > 0:
                arr = np.hstack([arr, np.zeros((arr.shape[0], pad_width))])
            combined_Y_padded.append(arr)
        return np.vstack(combined_Y_padded)

def save_path_check(save_folder='../', base_name='', islog=False, logname='log.txt'):
    os.makedirs(save_folder, exist_ok=True)
    numFile = 0
    while True:
        file_name = os.path.join(save_folder, f"{numFile}_{logname}")
        if os.path.isfile(file_name):
            numFile += 1
        else:
            break

    base_name = logname if islog else base_name
    if numFile-1>=0:
        numFile = numFile if islog else numFile-1
    newfile_name=os.path.join(save_folder, f"{numFile}_{base_name}")
            
    return newfile_name, numFile

def log_save(save_folder, base_name='log.txt', log_text=''):
    file_name, numFile = save_path_check(save_folder, base_name, islog=True)
    with open(file_name, 'w') as f:
        f.write(f"Run: {numFile}\n{log_text}")
    print(f"Log saved to: {file_name}")

def model_summary(weights, biases, x_size, y_size):
    alarm = "\n======== MODEL SUMMARY ========"
    total_params = 0
    prev_dim = x_size

    for i, (w, b) in enumerate(zip(weights, biases)):
        out_dim = b.shape[0]
        params = (prev_dim * out_dim) + out_dim
        alarm += f"\nLayer {i+1}: input={prev_dim}, output={out_dim}, params={params:,}"
        #print(alarm)
        prev_dim = out_dim
        total_params += params

    alarm += f"\nTotal trainable parameters: {total_params:,}"
    alarm += f"\nInput features: {x_size}, Output features: {y_size}"
    alarm += f"\n ================================\n"
    print_history = alarm
    print(alarm)
    return print_history

# --------------------------- Save epoch info ---------------------------
def save_epoch_info(epoch_info, save_folder):
    os.makedirs(save_folder, exist_ok=True)
    fname = os.path.join(save_folder, "epoch_info.txt")

    # Safety check
    if not epoch_info:
        print("No epoch info to save.")
        return

    print("\n=== Saving epoch information ===")
    print(f"Number of epochs: {len(epoch_info)}")
    print(f"=== Saved to: {fname}\n")

    # Convert list of dicts → dict of lists
    keys = epoch_info[0].keys()  # all dicts share same keys
    data = np.column_stack([[d[k] for d in epoch_info] for k in keys])

    # Save to file
    header = ", ".join(keys)
    np.savetxt(fname, data, fmt="%.6f", delimiter=",", header=header, comments='')

    print("✅ Epoch information saved successfully.")
 