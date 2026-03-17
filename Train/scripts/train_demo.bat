@echo off
set PYTHONPATH=../../Train;%PYTHONPATH%

python E:\AdelaiDepth-main\LeReS\Train\tools\train.py ^
--dataroot datasets ^
--backbone resnet50 ^
--load_ckpt e:\output\Jul31-22-54-57_DESKTOP-9IRUCP0\ckpt\epoch4_step94000.pth ^
--dataset_list megadepth ^
--batchsize 4 ^
--base_lr 0.002 ^
--use_tfboard ^
--thread 8 ^
--loss_mode _ranking-edge_pairwise-normal-regress-edge_msgil-normal_meanstd-tanh_pairwise-normal-regress-plane_ranking-edge-auxi_meanstd-tanh-auxi_ ^
--epoch 15 ^
--lr_scheduler_multiepochs 5 ^
--val_step 1000 ^
--snapshot_iters 2000 ^
--log_interval 5

