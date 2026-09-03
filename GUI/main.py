import sys
from PyQt6.QtWidgets import QApplication
from GUI.main_window import PipelineSimulatorGUI

def main():
    app = QApplication(sys.argv)
    
    # Increase font size for entire application
    font = app.font()
    font.setPointSize(10)
    app.setFont(font)
    
    # Force dark mode style
    app.setStyle("Fusion")
    
    window = PipelineSimulatorGUI()
    
    # Use the apply_dark_theme method from the class
    window.apply_dark_theme()
    
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
