import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

def penalized_mse_loss2(y_true, y_pred, alpha=0.15, beta=0.05, beta_w = 2):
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
    loss1 = mse + alpha * grad_mse
    loss11 = weighted_mse + alpha * grad_mse

    d2y_true = dy_true[:, 1:] - dy_true[:, :-1]
    d2y_pred = dy_pred[:, 1:] - dy_pred[:, :-1]
    curv_loss = tf.reduce_mean(tf.square(d2y_true - d2y_pred))
    loss2 = mse + alpha*grad_mse + beta*curv_loss 
    loss22 = weighted_mse + alpha*grad_mse + beta*curv_loss 
    hist+=f"\nmse={mse} , weighted_mse={weighted_mse}"
    hist+=f"\nloss1 (weighted_mse + alpha * grad_mse) ={loss1} , loss2(weighted_mse + alpha*grad_mse + beta*curv_loss)={loss2}"

    return mse, weighted_mse, loss1, loss11,loss2, loss22, hist

def to_log(train_Y, val_Y, test_Y, eps, do_log = "False", Print_history = None):
    
    eps_train = 1e-6
    eps_val   = 1e-6
    eps_test  = 1e-6
    if do_log == "log10": 
        # 2) Robust scaling (column-wise: per wavelength) # uses median and IQR
        train_Y_log = np.log10(train_Y + eps_train)
        val_Y_log   = np.log10(val_Y   + eps_val)
        test_Y_log  = np.log10(test_Y  + eps_test)

    elif do_log == "log1p":
        # 1) log1p transform (safe for zero)
        train_Y_log = np.log1p(train_Y)
        val_Y_log   = np.log1p(val_Y)
        test_Y_log  = np.log1p(test_Y)
       
    elif do_log == "nolog":
        train_Y_log = train_Y
        val_Y_log   = val_Y
        test_Y_log  = test_Y
    else:
        print("log not defined")
    
    alarm = f"\n do_log={do_log}"
    alarm += f"\ntrain_Y_log shape: {train_Y_log.shape}, val_Y_log shape: {val_Y_log.shape}, test_Y_log shape: {test_Y_log.shape}"
    alarm += f"\ntrain_Y_log sample: {train_Y_log[0]}, val_Y_log sample: {val_Y_log[0]}, test_Y_log sample: {test_Y_log[0]}"
    alarm += f"\neps_train: {eps_train}, eps_val: {eps_val}, eps_test: {eps_test}"
    alarm+= f"\ntrain_Y_log min: {np.min(train_Y_log)}, max: {np.max(train_Y_log)}, mean: {np.mean(train_Y_log)}, std: {np.std(train_Y_log)}"
    alarm+= f"\nval_Y_log min: {np.min(val_Y_log)}, max: {np.max(val_Y_log)}, mean: {np.mean(val_Y_log)}, std: {np.std(val_Y_log)}"
    alarm+= f"\ntest_Y_log min: {np.min(test_Y_log)}, max: {np.max(test_Y_log)}, mean: {np.mean(test_Y_log)}, std: {np.std(test_Y_log)}"
   
    print(alarm)
    if Print_history is None:
        Print_history = []
    Print_history.append(alarm)

    return train_Y_log, val_Y_log, test_Y_log, Print_history

def compute_bounding_box(centers, radii):
    """
    Computes xmin, xmax, ymin, ymax for ALL circles.
    """
    xs = []
    ys = []
    for (x, y), r in zip(centers, radii):
        xs.extend([x - r, x + r])
        ys.extend([y - r, y + r])
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return xmin, xmax, ymin, ymax

def plot_circles(centers, radii, title="No-overlap circles", save_folder="", i=0, visual=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if visual is not None:
        xmin, xmax, ymin, ymax = compute_bounding_box(centers, radii)
        fig, ax = plt.subplots(figsize=(8,8))
        ax.set_aspect('equal', adjustable='box')
        for (x,y), r in zip(centers, radii):
            ax.add_patch(Circle((x,y), r, fill=False))
        ax.plot(centers[:,0], centers[:,1], 'o-', linewidth=0.6)
        m = radii.max() + 10
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("x (nm)"); ax.set_ylabel("y (nm)")
        ax.set_title(title); ax.grid(True)  
        if visual=="save":
            os.makedirs(save_folder, exist_ok=True)
            fig.savefig(f'{save_folder}/circle_{i+1}.png', dpi=300)  # change path or format if needed
            plt.close(fig)
        else:
            plt.show(fig)

def round10(x):
    x= np.round(x*10)/10
    return x
def round100(x):
    x= np.round(x*100)/100
    return x
print(round100(1.196))            

def parse_circle_params(x_val_orig, num_circs = 2):
    """
    Converts a 1D array of [x1,y1,...,xn,yn,r1,...,rn] into centers and radii.
    """
    #x_val_orig = np.array(x_val_orig)
    
    # First 2*num_circs values are centers
    #centers = x_val_orig[:2*num_circs].reshape(num_circs, 2)
    
    # Last num_circs values are radii
    #radii = x_val_orig[2*num_circs:2*num_circs+num_circs]
    """
    Converts array [x1..xn, y1..yn, r1..rn] to centers and radii.
    """
    num_circs = len(x_val_orig) // 3
    arr = np.array(x_val_orig)
    if len(arr) != 3*num_circs:
        raise ValueError(f"Array length {len(arr)} does not match 3*num_circs={3*num_circs}")
    
    
    # Split x and y
    xs = arr[:num_circs]
    ys = arr[num_circs:2*num_circs]
    
    # Stack into centers
    centers = np.column_stack((xs, ys))
    
    # Radii
    radii = arr[2*num_circs:]
    
    return centers, radii

def compute_gaps(centers, radii):
    """
    Computes gaps between all pairs of circles.
    
    Parameters
    ----------
    centers : array-like, shape (n, 2)
        [[x1,y1],[x2,y2],...]
    radii : array-like, shape (n,)
        [r1, r2, ...]
    
    Returns
    -------
    gaps : list of tuples
        [(i, j, gap_ij), ...] for all pairs i<j
    """
    from itertools import combinations

    centers = np.array(centers)
    radii = np.array(radii)
    
    gaps = []
    for i, j in combinations(range(len(centers)), 2):
        c1, c2 = centers[i], centers[j]
        r1, r2 = radii[i], radii[j]
        
        center_dist = np.linalg.norm(c1 - c2)
        gap = center_dist - (r1 + r2)
        
        gaps.append((i, j, gap))
    return gaps