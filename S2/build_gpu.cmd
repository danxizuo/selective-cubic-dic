@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist build mkdir build
set "flags=-O3 -std=c++17 -arch=sm_89 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler /utf-8"
nvcc %flags% dic_icgn.cu -o build\selfcheck.exe
if errorlevel 1 exit /b 1
build\selfcheck.exe
if errorlevel 1 exit /b 1
if exist strain_gpu.cu nvcc %flags% -shared strain_gpu.cu -o build\strain_gpu.dll
