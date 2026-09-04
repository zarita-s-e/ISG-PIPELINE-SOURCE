# ==============================================================================
# INTERACTIVE DIALOG WINDOWS
# ------------------------------------------------------------------------------
# This module defines modal dialog windows that interrupt the main application 
# flow to gather specific, structured input from the user. 
# 
# Currently implements `CompositionDialog`, which strictly manages the input of 
# complex natural gas molar fractions, ensuring mathematical validity (sum <= 1.0) 
# before passing the data to the CoolProp thermodynamic backend.
# ==============================================================================

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, 
    QDoubleSpinBox, QPushButton, QScrollArea, QWidget, QMessageBox
)

class CompositionDialog(QDialog):
    """
    Modal Dialog for inputting and validating gas composition mole fractions.
    
    Context:
    The thermodynamic engine (CoolProp) requires precise molar fractions of 
    gas constituents (Methane, Ethane, etc.) to calculate the Equation of State (EOS).
    This dialog enforces that user inputs are physically valid and correctly formatted.
    """
    
    def __init__(self, parent=None, initial_composition=None):
        super().__init__(parent)
        self.setWindowTitle("Define Gas Composition")
        self.setGeometry(200, 200, 800, 650)
        self.setModal(True) # Block interaction with main window until closed
        
        # Apply dark theme matching main GUI
        self.apply_dark_theme()
        
        # Available components supported by the CoolProp HEOS backend
        self.components = [
            "Methane", "Ethane", "Propane", "n-Butane", "IsoButane",
            "n-Pentane", "Isopentane", "Neopentane", "n-Hexane", "n-Heptane", 
            "n-Octane", "n-Nonane", "n-Decane",
            "Nitrogen", "CarbonDioxide", "Hydrogen", "HydrogenSulfide",
            "Water", "Helium", "Argon", "Oxygen"
        ]
        
        # Default composition representing a typical pipeline-quality natural gas
        default_composition = {
            "Nitrogen": 0.021844,
            "CarbonDioxide": 0.000156,
            "Methane": 0.963636,
            "Ethane": 0.012160,
            "Propane": 0.001440,
            "IsoButane": 0.000175,
            "n-Butane": 0.000163,
            "Isopentane": 0.000066,
            "n-Pentane": 0.000020,
            "Neopentane": 0.0,
            "n-Hexane": 0.000035,
            "n-Heptane": 0.0,
            "n-Octane": 0.0,
            "n-Nonane": 0.0,
            "n-Decane": 0.0,
        }
        
        self.composition = initial_composition if initial_composition else default_composition
        self.input_fields = {}
        
        self.init_ui()
    
    def apply_dark_theme(self):
        """Apply strict CSS styling to ensure a consistent dark mode aesthetic."""
        self.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
                color: #dcdcdc;
            }
            QGroupBox {
                background-color: #2a2a2a;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 10px;
                font-weight: bold;
                color: #dcdcdc;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                padding: 2px 5px;
                color: #dcdcdc;
            }
            QLabel {
                color: #dcdcdc;
                background-color: transparent;
            }
            QDoubleSpinBox {
                background-color: #3a3a3a;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 3px;
                color: #ffffff;
                font-size: 9pt;
            }
            QDoubleSpinBox:focus {
                border: 1px solid #0078d4;
                background-color: #4a4a4a;
            }
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
                background-color: #505050;
                border: 1px solid #666666;
                width: 16px;
            }
            QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
                background-color: #606060;
            }
            QDoubleSpinBox::up-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-bottom: 6px solid #dcdcdc;
                width: 0px;
                height: 0px;
            }
            QDoubleSpinBox::down-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 6px solid #dcdcdc;
                width: 0px;
                height: 0px;
            }
            QPushButton {
                background-color: #4a4a4a;
                border: 1px solid #666666;
                border-radius: 4px;
                padding: 6px 12px;
                min-height: 28px;
                color: #ffffff;
                font-weight: bold;
                font-size: 10pt;
            }
            QPushButton:hover {
                background-color: #5a5a5a;
            }
            QPushButton:pressed {
                background-color: #3a3a3a;
            }
            QScrollArea {
                background-color: #2a2a2a;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
            }
            QScrollArea > QWidget > QWidget {
                background-color: #2a2a2a;
            }
            QScrollBar:vertical {
                background-color: #2a2a2a;
                width: 14px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background-color: #555555;
                border-radius: 7px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #666666;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                border: none;
                background: none;
            }
        """)
    
    def init_ui(self):
        """Construct and layout the dialog's widgets."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)
        
        # Title
        title = QLabel("Gas Composition Editor")
        title.setStyleSheet("font-size: 16pt; font-weight: bold; color: #ffffff;")
        layout.addWidget(title)
        
        # Info label
        info = QLabel("💡 Enter mole fractions (sum ≤ 1.0). Values will be normalized automatically.")
        info.setStyleSheet("color: #88ccff; font-size: 10pt;")
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Main groupbox for composition
        comp_group = QGroupBox("Component Mole Fractions")
        comp_layout = QVBoxLayout()
        comp_layout.setSpacing(10)
        comp_layout.setContentsMargins(15, 15, 15, 15)
        
        # Scroll area for components (accommodates 21 components without breaking layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_widget)
        scroll_layout.setSpacing(8)
        scroll_layout.setContentsMargins(5, 5, 5, 5)
        
        # Create input spinner for each CoolProp component
        for component in self.components:
            row_layout = QHBoxLayout()
            
            label = QLabel(f"{component}:")
            label.setMinimumWidth(150)
            label.setStyleSheet("color: #dcdcdc; font-size: 10pt;")
            row_layout.addWidget(label)
            
            # Using QDoubleSpinBox enforces strict numeric input, preventing string parsing errors downstream
            spinbox = QDoubleSpinBox()
            spinbox.setMinimum(0.0)
            spinbox.setMaximum(1.0)
            spinbox.setDecimals(8)  # Require high precision for trace elements
            spinbox.setSingleStep(0.001)
            spinbox.setFixedWidth(150)
            
            # Set initial value if available
            if component in self.composition:
                spinbox.setValue(self.composition[component])
            else:
                spinbox.setValue(0.0)
            
            # Dynamically recalculate the total sum whenever any value is altered
            spinbox.valueChanged.connect(self.update_sum)
            
            row_layout.addWidget(spinbox)
            row_layout.addStretch()
            
            scroll_layout.addLayout(row_layout)
            self.input_fields[component] = spinbox
        
        scroll_layout.addStretch()
        scroll.setWidget(scroll_widget)
        comp_layout.addWidget(scroll)
        comp_group.setLayout(comp_layout)
        layout.addWidget(comp_group)
        
        # Sum validation groupbox
        sum_group = QGroupBox("Validation")
        sum_layout = QVBoxLayout()
        sum_layout.setContentsMargins(15, 15, 15, 15)
        
        self.sum_label = QLabel("Sum: 0.000000")
        self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #ffaa00;")
        sum_layout.addWidget(self.sum_label)
        
        sum_group.setLayout(sum_layout)
        layout.addWidget(sum_group)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.validate_btn = QPushButton("  ✔  Validate & Save")
        self.validate_btn.clicked.connect(self.validate_and_save)
        self.validate_btn.setStyleSheet("""
            QPushButton {
                background-color: #2d7a2d;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #3a9a3a;
            }
        """)
        
        cancel_btn = QPushButton("✗ Cancel")
        cancel_btn.clicked.connect(self.close)
        
        button_layout.addWidget(self.validate_btn)
        button_layout.addWidget(cancel_btn)
        button_layout.addStretch()
        
        layout.addLayout(button_layout)
        
        # Initial sum update
        self.update_sum()
    
    def update_sum(self):
        """
        Dynamically calculate and color-code the sum of all mole fractions to give 
        the user instant visual feedback on physical validity.
        """
        total = 0.0
        for spinbox in self.input_fields.values():
            total += spinbox.value()
        
        self.sum_label.setText(f"Sum: {total:.8f}")
        
        # Color code the sum indicator
        if 0.0 < total <= 1.0:
            # Valid range - green
            self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #00ff00;")
        elif total == 0.0:
            # Empty - orange
            self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #ffaa00;")
        else:
            # Invalid (> 1.0) - red (unphysical mass fraction)
            self.sum_label.setStyleSheet("font-size: 12pt; font-weight: bold; color: #ff0000;")
    
    def validate_and_save(self):
        """
        Ensure composition is physically possible before closing the dialog.
        Note: The actual normalization (forcing sum strictly == 1.0) is handled 
        by the fluid manager backend, as long as this sum is <= 1.0.
        """
        composition = {}
        total = 0.0
        
        for component, spinbox in self.input_fields.items():
            value = spinbox.value()
            if value > 0:
                composition[component] = value
                total += value
        
        if total > 1.0:
            QMessageBox.warning(self, "Invalid Composition", 
                              f"Sum of mole fractions cannot exceed 1.0\nCurrent sum: {total:.8f}")
            return
        
        if total == 0.0 or not composition:
            QMessageBox.warning(self, "Empty Composition", 
                              "Please enter at least one component with a non-zero value")
            return
        
        # Store composition (will be normalized by FluidManager later)
        self.composition = composition
        self.accept()
    
    def get_composition(self):
        """Return the validated composition dictionary to the caller."""
        return self.composition
