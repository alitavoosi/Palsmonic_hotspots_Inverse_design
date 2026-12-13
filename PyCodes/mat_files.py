import scipy.io as sio
filename=f"../RawTrainData_2NPs_PygeneratedCode"
# Load the .mat file
mat_data = sio.loadmat(f'{filename}/50ta/results/1_Lumerical_data.mat')

# Access variables from the .mat file
# mat_data is a dictionary where keys are variable names
for key in mat_data.keys():
    print(f"{key}: {mat_data[key]}")