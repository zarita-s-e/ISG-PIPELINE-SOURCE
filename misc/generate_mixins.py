import os

source_file = "GUI.py"
with open(source_file, "r") as f:
    lines = f.readlines()

def write_mixin(filename, class_name, start_line, end_line, extra_methods=None):
    with open(filename, "w") as f:
        f.write("from PyQt6.QtWidgets import *\n")
        f.write("from PyQt6.QtCore import *\n")
        f.write("from PyQt6.QtGui import *\n")
        f.write("import os\n")
        f.write("import pandas as pd\n")
        f.write("import numpy as np\n")
        f.write("\n")
        f.write(f"class {class_name}:\n")
        f.writelines(lines[start_line-1:end_line])
        if extra_methods:
            for sl, el in extra_methods:
                f.write("\n")
                f.writelines(lines[sl-1:el])

write_mixin("GUI/tabs/steady_state.py", "SteadyStateMatchingTabMixin", 2085, 2333)
write_mixin("GUI/tabs/transient.py", "TransientMatchingTabMixin", 2334, 2674)
write_mixin("GUI/tabs/results.py", "ResultsTabMixin", 2675, 2812)

# For Export, extracting create_export_tab to the end of _export_summary_data
write_mixin("GUI/tabs/export.py", "ExportTabMixin", 2813, 3480)

