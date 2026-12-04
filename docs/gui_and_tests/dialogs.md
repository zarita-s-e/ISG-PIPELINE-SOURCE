# Modal Dialogs (`GUI/dialogs.py` & `WaitDialog`)

Verified against `GUI/dialogs.py` (lines 1–335) and `GUI/main_window.py` (lines 46–71, 967–993) on 2026-11-30.

## 1. Overview

The GUI defines two custom `QDialog` subclasses across the codebase:
1. **`CompositionDialog`** (`GUI/dialogs.py:17`): Interactive modal editor for 21 CoolProp natural-gas component mole fractions, enforcing $0 < \sum_i x_i \le 1.0$ with live 8-decimal sum feedback.
2. **`WaitDialog`** (`GUI/main_window.py:46`): Lightweight window-modal busy indicator displayed during synchronous JSON configuration import and export (`GUI/main_window.py:1137, 1453`).

---

## 2. `CompositionDialog` (`GUI/dialogs.py:17`)

Inherits from `PyQt6.QtWidgets.QDialog`. Invoked exclusively by `PipelineSimulatorGUI.open_composition_dialog()` (`GUI/main_window.py:967-993`) when the user clicks **🧪 Define Gas Composition** (`self.composition_btn`, `GUI/tabs/fluid.py:83`) on the **Fluid** tab.

### Supported CoolProp Components & Default Mole Fractions (`GUI/dialogs.py:37-62`)

`self.components` (`GUI/dialogs.py:37-43`) defines 21 CoolProp HEOS pure-fluid identifiers in display order. When `initial_composition` is `None` or empty/falsy, `default_composition` (`GUI/dialogs.py:46-62`) supplies 15 hydrocarbon/inert entries (representing ISG pipeline-quality gas) while the remaining 6 components initialize to `0.0`:

| # | Component Key (CoolProp HEOS Name) | Default Mole Fraction | Spinbox Initialized From |
|---|---|---|---|
| 1 | `"Methane"` | `0.963636` | `default_composition` |
| 2 | `"Ethane"` | `0.012160` | `default_composition` |
| 3 | `"Propane"` | `0.001440` | `default_composition` |
| 4 | `"n-Butane"` | `0.000163` | `default_composition` |
| 5 | `"IsoButane"` | `0.000175` | `default_composition` |
| 6 | `"n-Pentane"` | `0.000020` | `default_composition` |
| 7 | `"Isopentane"` | `0.000066` | `default_composition` |
| 8 | `"Neopentane"` | `0.0` | `default_composition` |
| 9 | `"n-Hexane"` | `0.000035` | `default_composition` |
| 10 | `"n-Heptane"` | `0.0` | `default_composition` |
| 11 | `"n-Octane"` | `0.0` | `default_composition` |
| 12 | `"n-Nonane"` | `0.0` | `default_composition` |
| 13 | `"n-Decane"` | `0.0` | `default_composition` |
| 14 | `"Nitrogen"` | `0.021844` | `default_composition` |
| 15 | `"CarbonDioxide"` | `0.000156` | `default_composition` |
| 16 | `"Hydrogen"` | `0.0` | Fallback `0.0` (`:226`) |
| 17 | `"HydrogenSulfide"` | `0.0` | Fallback `0.0` (`:226`) |
| 18 | `"Water"` | `0.0` | Fallback `0.0` (`:226`) |
| 19 | `"Helium"` | `0.0` | Fallback `0.0` (`:226`) |
| 20 | `"Argon"` | `0.0` | Fallback `0.0` (`:226`) |
| 21 | `"Oxygen"` | `0.0` | Fallback `0.0` (`:226`) |

Default sum:
$$\sum_{i=1}^{21} x_{i,\text{default}} = 0.99969500 \le 1.0$$

Exact normalization to $\sum_i \tilde{x}_i = 1.0$ is deferred to `engine.utils.normalize_composition(self.gas_composition)` inside `PipelineSimulatorGUI.generate_pvt_lookup()` (`GUI/main_window.py:1876`).

### Instance Attributes

| Attribute | Type | Set At | Description |
|---|---|---|---|
| `self.components` | `list[str]` | `GUI/dialogs.py:37` | Ordered list of 21 CoolProp component names |
| `self.composition` | `dict[str, float]` | `GUI/dialogs.py:64, 330` | Active composition dict; overwritten with strictly positive (`> 0`) entries upon `validate_and_save()` |
| `self.input_fields` | `dict[str, QDoubleSpinBox]` | `GUI/dialogs.py:65, 235` | Maps each component name to its `QDoubleSpinBox` (`range=[0.0, 1.0]`, `decimals=8`, `singleStep=0.001`, `fixedWidth=150`) |
| `self.sum_label` | `QLabel` | `GUI/dialogs.py:248` | Live mole-fraction total readout (`"Sum: 0.99969500"`) |
| `self.validate_btn` | `QPushButton` | `GUI/dialogs.py:258` | `"  ✔  Validate & Save"` button, connected to `self.validate_and_save` |

### Methods Reference

#### `__init__(self, parent=None, initial_composition=None)` (`GUI/dialogs.py:27`)

| Parameter | Type | Units | Default | Meaning |
|---|---|---|---|---|
| `parent` | `QWidget \| None` | — | `None` | Parent window (`PipelineSimulatorGUI` when called at `main_window.py:969`) |
| `initial_composition` | `dict[str, float] \| None` | mole fraction `[-]` | `None` | Pre-populated mole fractions; if `None` or empty dict `{}`, falls back to `default_composition` (`:64`) |

Sets window title `"Define Gas Composition"`, geometry `(200, 200, 800, 650)`, `setModal(True)` (`:29-31`), applies dark stylesheet via `self.apply_dark_theme()`, initializes `self.components` and `self.composition`, and calls `self.init_ui()` (`:67`).

#### `apply_dark_theme(self) -> None` (`GUI/dialogs.py:69`)

Applies a self-contained CSS stylesheet (`:71-172`) styling `QDialog` (`#1e1e1e`), `QGroupBox` (`#2a2a2a`), `QLabel`, `QDoubleSpinBox` (`#3a3a3a`, `#0078d4` focus border, custom CSS triangle arrows), `QPushButton`, `QScrollArea`, and vertical `QScrollBar`.

#### `init_ui(self) -> None` (`GUI/dialogs.py:174`)

1. Builds header `"Gas Composition Editor"` (`16pt` bold) and info hint `"💡 Enter mole fractions (sum ≤ 1.0). Values will be normalized automatically."` (`:181-189`).
2. Creates a scrollable `"Component Mole Fractions"` `QGroupBox` (`QScrollArea`, `setWidgetResizable(True)`, `:192-241`) containing 21 rows. Each row's `QDoubleSpinBox.valueChanged` signal connects to `self.update_sum` (`:229`).
3. Adds `"Validation"` `QGroupBox` holding `self.sum_label` (`:244-253`).
4. Adds `"  ✔  Validate & Save"` (`self.validate_btn` → `self.validate_and_save`) and `"✗ Cancel"` (`cancel_btn` → `self.close`) (`:256-277`).
5. Calls `self.update_sum()` once (`:280`) to synchronize `self.sum_label` with initial spinbox values.

#### `update_sum(self) -> None` (`GUI/dialogs.py:282`)

Connected to every `spinbox.valueChanged` signal. Computes $\text{total} = \sum_{c} \text{spinbox}_c.\text{value}()$, formats `Sum: {total:.8f}` (`:291`), and color-codes `self.sum_label`:

| Condition | Color Hex | Visual Meaning |
|---|---|---|
| `0.0 < total <= 1.0` | `#00ff00` (Green) | Physically valid (can be normalized to `1.0`) |
| `total == 0.0` | `#ffaa00` (Orange) | Empty composition |
| `total > 1.0` | `#ff0000` (Red) | Unphysical sum exceeding unity |

#### `validate_and_save(self) -> None` (`GUI/dialogs.py:304`)

1. Collects all components with `spinbox.value() > 0` into `composition` and sums `total` (`:310-317`). Zero-valued components are stripped from the returned dictionary.
2. **Guard 1 (`total > 1.0`, `:319-322`):** Shows `QMessageBox.warning(self, "Invalid Composition", ...)` and returns without closing.
3. **Guard 2 (`total == 0.0 or not composition`, `:324-327`):** Shows `QMessageBox.warning(self, "Empty Composition", ...)` and returns without closing.
4. Stores `self.composition = composition` (`:330`) and calls `self.accept()` (`:331`), returning `QDialog.DialogCode.Accepted` to `dialog.exec()`.

#### `get_composition(self) -> dict[str, float]` (`GUI/dialogs.py:333`)

Returns `self.composition` (`dict[str, float]` mapping CoolProp component name to unnormalized positive mole fraction).

### Usage Pattern (`GUI/main_window.py:967-978`)

```python
dialog = CompositionDialog(self, self.gas_composition)
if dialog.exec() == QDialog.DialogCode.Accepted:
    self.gas_composition = dialog.get_composition()
```

---

## 3. `WaitDialog` (`GUI/main_window.py:46`)

Defined at the top of `GUI/main_window.py` (`lines 46–71`) rather than `GUI/dialogs.py`. Used as a non-closable modal busy banner while `import_configuration()` (`main_window.py:1137-1145, 1423`) and `export_configuration()` (`main_window.py:1453-1460, 1469`) read/write JSON files and populate tables on the main thread.

### Constructor Signature (`GUI/main_window.py:51`)

```python
WaitDialog(message: str, parent: QWidget | None = None)
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `message` | `str` | *required* | Status text displayed beside the `⏳` icon (`self.label`, `#MessageLabel`) |
| `parent` | `QWidget \| None` | `None` | Parent window for `Qt.WindowModality.WindowModal` blocking |

**Behavior details:**
- Sets window flags `Dialog | CustomizeWindowHint | WindowTitleHint` (`:55`), deliberately omitting `WindowCloseButtonHint` so the user cannot dismiss the dialog mid-import/export.
- Fixed initial size `300 × 100` px (`:70`), dark background `#2b2b2b` (`:57`).
- Because import/export execute synchronously on the GUI thread, callers spin `QApplication.processEvents()` in a `0.15 s` loop (`main_window.py:1143-1145, 1458-1460`) right after `progress.show()` to force X11/Wayland to paint the dialog before blocking I/O begins.

---

## 4. Edge Cases & Subtle Behaviors

1. **Floating-point tolerance near `1.0` (`GUI/dialogs.py:294, 319`):** Both `update_sum()` and `validate_and_save()` test strict IEEE-754 `total <= 1.0` / `total > 1.0` with no epsilon slack (e.g. `1e-9`). If a user enters decimal fractions whose binary float sum is `1.0000000000000002`, `total > 1.0` triggers `"Invalid Composition"` even though `sum_label` displays `Sum: 1.00000000` in red.
2. **Falsy `initial_composition={}` fallback (`GUI/dialogs.py:64`):** `initial_composition if initial_composition else default_composition` treats an empty dict `{}` identically to `None`, silently restoring the 15-component default ISG mixture.
3. **Unrecognized component keys in imported JSON (`GUI/dialogs.py:223`):** If `self.gas_composition` imported from JSON contains a CoolProp alias not in `self.components` (e.g., `"CO2"` instead of `"CarbonDioxide"`, or `"i-Butane"` instead of `"IsoButane"`), `CompositionDialog` ignores that key when building spinboxes and drops it permanently if the user clicks **Validate & Save**.
4. **Cancel button calls `self.close()` (`GUI/dialogs.py:271`):** `cancel_btn` connects to `self.close` rather than `self.reject`. Because `QDialog` defaults its result code to `DialogCode.Rejected` (`0`) until `self.accept()` is called, `dialog.exec() == QDialog.DialogCode.Accepted` in `main_window.py:972` still evaluates to `False` as intended.

## 5. Cross-Links

- Caller & composition normalization: [main_window.md](main_window.md) (`open_composition_dialog`, `generate_pvt_lookup`)
- Fluid tab UI hosting the composition button: [tabs.md](tabs.md#2-fluid-tab-guitabsfluidpy)
- Multicomponent CoolProp backend consuming composition: [threads.md](threads.md#3-pvtgenerationthreadmulti-guithreadspy86), [../engine/pvt.md](../engine/pvt.md)
