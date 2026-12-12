@echo off
setlocal
pushd "%~dp0.."
if not defined VCToolsInstallDir call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist build mkdir build
if not exist build\olen mkdir build\olen
set "flags=-O3 -std=c++17 -arch=sm_89 -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler /utf-8,/openmp,/arch:AVX2,/O2 -lineinfo"
if "%~1"=="" (
    for %%R in (15 10 20) do (
        call :compile %%R double
        if errorlevel 1 exit /b 1
    )
    call :compile 15 mixed
    if errorlevel 1 exit /b 1
) else (
    call :compile %1 %2
    if errorlevel 1 exit /b 1
)
popd
exit /b 0
:compile
set "extra="
if "%2"=="mixed" set "extra=-DMIXED"
nvcc %flags% %extra% -DRADIUS=%1 -shared olen\engine.cu -o build\olen\r%1_%2.dll
exit /b %errorlevel%
