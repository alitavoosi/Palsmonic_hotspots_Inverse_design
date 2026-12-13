#!/bin/bash

# ==== PARAMETERS TO SWEEP ====
scalers_x=("MinMax" "StandardScaler")
scalers_y=("MinMax" "RobustScaler" "StandardScaler")
logs=("True" "False")
layers=(3 4 5)
hidden_units=(128 256)
n_batch=(32 64 128)
lr_rate=(0.01 0.005 0.001 0.0005 0.0001)

run_id=1

for sx in "${scalers_x[@]}"; do
for sy in "${scalers_y[@]}"; do
for do_log in "${logs[@]}"; do
for L in "${layers[@]}"; do
for H in "${hidden_units[@]}"; do
for n_batchi in "${n_batch[@]}"; do
for lr_ratex in "${lr_rate[@]}"; do

    RUN_NAME=$(printf "Run%02d" "$run_id")

    echo "===================="
    echo "RUN $run_id: scaler_x=$sx  scaler_y=$sy  do_log=$do_log  L=$L  H=$H n_batch=$n_batchi lr_rate=$lr_ratex"
    echo "===================="

    # ---------- TRAIN ----------
    python Step1-Train.py \
        --num_layers "$L" \
        --scaler_type_x "$sx" \
        --scaler_type_y "$sy" \
        --do_log "$do_log" \
        --weight_name_save "L${L}_H${H}_n_batch${n_batchi}_lr_rate${lr_ratex}_${sx}_${sy}_log_${do_log}/" \
        --weight_name_load "" \
        --n_hidden "$H" \
        --n_batch "$n_batchi" \
        --lr_rate "$lr_ratex" \
        --numEpochs 1000 \
        --reuse_weights False
        > "${RUN_NAME}_train.log" 2>&1
    # ---------- COMPARE ----------
    python Step2-Compare.py \
        --num_layers "$L" \
        --scaler_type_x "$sx" \
        --scaler_type_y "$sy" \
        --do_log "$do_log" \
        --weight_name_load "L${L}_H${H}_n_batch${n_batchi}_lr_rate${lr_ratex}_${sx}_${sy}_log_${do_log}/" \
        --save_folder_results "${RUN_NAME}_${sx}_${sy}_log_${do_log}/"
        > "${RUN_NAME}_compare.log" 2>&1
    run_id=$((run_id+1))

done
done
done
done
done
done
done