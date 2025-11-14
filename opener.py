from fmpy import extract

unzip_dir = extract(r"F:\Virtual-Ev_Challenge 1 - Copy\Virtual-Ev_Challenge\Abstract_Supervisory_Control.fmu")
print("Extracted to:", unzip_dir)

import os
for root, dirs, files in os.walk(unzip_dir):
    for file in files:
        print(os.path.join(root, file))
