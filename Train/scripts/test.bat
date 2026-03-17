@echo off

REM ตั้งค่า Environment Variables
set PYTHONPATH=..\..\Train;%PYTHONPATH%
set CUDA_VISIBLE_DEVICES=0

REM กำหนดเวลาปัจจุบันในรูปแบบ YYYY-MM-DD_HH-MM-SS
for /f "tokens=2 delims==" %%I in ('"wmic os get localdatetime /value | findstr LocalDateTime"') do set TIME=%%I
set TIME=%TIME:~0,4%-%TIME:~4,2%-%TIME:~6,2%_%TIME:~8,2%-%TIME:~10,2%-%TIME:~12,2%

REM แทนเครื่องหมาย : ด้วย - (Windows ไม่รองรับ :)
set TIME=%TIME::=-%

REM กำหนดชื่อไฟล์ Log
set LOG=%TIME%.txt

REM รัน Python Script และบันทึกผลลัพธ์ลงในไฟล์ Log
python E:\AdelaiDepth-main\LeReS\Train\tools\test_multiauxiv2_nyu.py ^
--dataroot .\datasets ^
--batchsize 1 ^
--load_ckpt e:\output\Sep04-13-34-23_DESKTOP-9IRUCP0\ckpt\epoch14_step282000.pth ^
%1 > %LOG% 2>&1

REM แสดงผลลัพธ์จาก Log บนหน้าจอ
type %LOG%
