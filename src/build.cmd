@echo off
setlocal
pushd "%~dp0"
if not defined VCToolsInstallDir call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist build mkdir build
set "radius=15"
if not "%1"=="" set "radius=%~1"
set "precision=double"
set "flags="
if /i "%~2"=="mixed" (
    set "precision=mixed"
    set "flags=-DMIXED"
)
if not defined CUDA_ARCH set "CUDA_ARCH=sm_89"
nvcc -O3 -std=c++17 -arch=%CUDA_ARCH% -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -Xcompiler /utf-8,/openmp,/arch:AVX2,/O2 -lineinfo -DRADIUS=%radius% %flags% -shared engine.cu -o build\r%radius%_%precision%.dll
set "status=%errorlevel%"
popd
exit /b %status%
