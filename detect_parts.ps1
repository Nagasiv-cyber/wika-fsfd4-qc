$escapedArgs = ($args | ForEach-Object { "'" + ($_ -replace "'", "'\''") + "'" }) -join " "
wsl -d Ubuntu-22.04 -- bash -c "/home/adminstrator/eagle-env/bin/python /mnt/c/Users/Administrator/.gemini/antigravity/scratch/locateanything-inspector/detect_parts.py $escapedArgs"
