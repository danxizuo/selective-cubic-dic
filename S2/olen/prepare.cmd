@echo off
setlocal
pushd "%~dp0.."
if not defined VCToolsInstallDir call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
if not exist build\olen mkdir build\olen
cl /nologo /std:c++17 /utf-8 /openmp /O2 /arch:AVX2 /EHsc /LD olen\prepare.cpp /Fobuild\olen\prepare.obj /Febuild\olen\prepare.dll
if errorlevel 1 exit /b 1
popd
exit /b 0
