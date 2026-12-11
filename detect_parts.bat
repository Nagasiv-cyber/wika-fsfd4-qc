@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0detect_parts.ps1" %*
