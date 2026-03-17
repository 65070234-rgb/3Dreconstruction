@echo off

:: ตั้งค่า PYTHONPATH
set PYTHONPATH=..\..\Train;%PYTHONPATH%

:: ตั้งค่าการมองเห็นของ GPU
set CUDA_VISIBLE_DEVICES=0

:: รันสคริปต์การฝึก
python ..\tools\train.py ^
--dataroot datasets ^
--backbone resnet50 ^
--dataset_list HRWSI Holopix50k ^
--batchsize 2 ^
--base_lr 0.001 ^
--use_tfboard ^
--thread 4 ^
--loss_mode _ranking-edge_pairwise-normal-regress-edge_msgil-normal_meanstd-tanh_pairwise-normal-regress-plane_ranking-edge-auxi_meanstd-tanh-auxi_ ^
--epoch 20 ^
--lr_scheduler_multiepochs 5 15 25 ^
--val_step 2000 ^
--snapshot_iters 2000 ^
--log_interval 10

pause
