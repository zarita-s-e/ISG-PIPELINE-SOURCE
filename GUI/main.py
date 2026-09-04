# ==============================================================================
# GUI ENTRY POINT
# ------------------------------------------------------------------------------
# The main execution script for launching the graphical user interface. 
# It instantiates the PyQt6 application, enforces a global dark-mode aesthetic, 
# and hands control over to the PyQt event loop.
# ==============================================================================

import sys
from PyQt6.QtWidgets import QApplication
from GUI.main_window import PipelineSimulatorGUI

def main():
    """
    Initialize and launch the Pipeline Simulator GUI application.
    """
    app = QApplication(sys.argv)
    
    # Increase font size for entire application to improve legibility of dense physical data
    font = app.font()
    font.setPointSize(10)
    app.setFont(font)
    
    # Force dark mode style across the entire Qt framework
    app.setStyle("Fusion")
    
    window = PipelineSimulatorGUI()
    
    # Use the apply_dark_theme method from the class to set specific color palettes
    window.apply_dark_theme()
    
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
