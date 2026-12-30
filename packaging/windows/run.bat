@echo off
rem Double-click to start Vet AI Tutor (works offline after install.bat).
title Vet AI Tutor
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1"
if errorlevel 1 pause
