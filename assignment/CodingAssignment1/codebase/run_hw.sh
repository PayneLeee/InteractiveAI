python iai/scripts/run_hw1.py \
    --expert_policy_file iai/policies/experts/Ant.pkl \
    --env_name Ant-v4 --exp_name bc_ant --n_iter 2 \
    --expert_data iai/expert_data/expert_data_Ant-v4.pkl \
    --do_dagger --video_log_freq -1