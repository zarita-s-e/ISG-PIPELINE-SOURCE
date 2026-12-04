# ==============================================================================
# PIPELINE SIMULATION VISUALIZATION ENGINE
# ------------------------------------------------------------------------------
# This module is responsible for the graphical representation of the simulation
# results. It translates the raw numerical arrays (pressures, mass flows, 
# line pack, temperatures) into interactive and static matplotlib visualizations.
# 
# Data Visualization Techniques:
#   - Spatial Profiles: Snapshots of P(x), m(x), T(x), ρ(x) along the pipeline
#     at specific time intervals, illustrating the propagation of pressure waves.
#   - Time-Series Analytics: Trendlines of inlet, midpoint, and outlet parameters
#     over the simulation horizon, critical for operational monitoring.
#   - Heatmaps (Hovmöller Diagrams): 2D spatiotemporal contours (Time vs. Space)
#     providing a macro-view of pipeline transients and wave attenuation.
#   - Conservation Diagnostics: Visual validation of the mass balance (Line Pack
#     derivatives vs. Net Boundary Flow), essential for numerical stability checks.
# 
# The aesthetics are styled with Seaborn (dark theme) for professional reporting.
# Interactive widgets allow the user to select specific points in time to interrogate
# the system state accurately.
# ==============================================================================
from typing import Tuple, Callable, Dict, Any, List, Optional

from engine.data_structures import *
from engine.boundary_conditions import *

from .properties import *
from .simulation import compute_line_pack, compute_mass_conservation_error

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import seaborn as sns

sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": "#1a1a1a",
    "figure.facecolor": "#121212",
    "grid.color": "#333333",
    "axes.labelcolor": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "text.color": "white",
    "axes.edgecolor": "#555555",
    "font.family": "monospace"
})

from pathlib import Path
from datetime import datetime, timedelta
import os

def _logo_path():
    """Resolve the repository-root In-Salah-Gas watermark logo path."""
    try:
        repo_root = Path(__file__).resolve().parent.parent
    except NameError:
        repo_root = Path.cwd()
    return str(repo_root / "assets" / "In-Salah-Gas.png")

def add_logo_watermark(fig, size_coeff=0.4, alpha=0.2):
    path = _logo_path()
    if not os.path.exists(path):
        return

    try:
        img = mpimg.imread(path)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)

        # Apply transparency correctly
        img = img.copy()
        if img.shape[-1] == 3:
            # Add alpha channel if missing
            alpha_channel = np.full(img.shape[:2] + (1,), alpha)
            img = np.concatenate((img, alpha_channel), axis=-1)
        else:
            img[..., 3] = img[..., 3] * alpha

        def compute_zoom_for_fig(f):
            w_in, h_in = f.get_size_inches()
            dpi = getattr(f, "dpi", 100) or 100
            desired_inches = size_coeff * min(w_in, h_in)
            desired_pixels = desired_inches * dpi
            img_width_px = img.shape[1] if img.shape[1] > 0 else 1
            return float(desired_pixels) / float(img_width_px)

        if hasattr(fig, "_logo_ab"):
            fig._logo_ab.remove()

        offset_image = OffsetImage(img, zoom=1.0, resample=True, interpolation="bilinear")

        ab = AnnotationBbox(
            offset_image,
            (0.5, 0.5),
            xycoords="figure fraction",
            frameon=False,
            box_alignment=(0.5, 0.5),
            pad=0
        )
        fig.add_artist(ab)
        fig._logo_ab = ab
        fig._logo_offset_image = offset_image

        def _on_resize(event):
            try:
                new_zoom = compute_zoom_for_fig(fig)
                fig._logo_offset_image.set_zoom(new_zoom)
                if fig.canvas is not None:
                    fig.canvas.draw_idle()
            except Exception:
                pass

        if hasattr(fig, "_logo_resize_cid"):
            fig.canvas.mpl_disconnect(fig._logo_resize_cid)

        cid = fig.canvas.mpl_connect("resize_event", _on_resize)
        fig._logo_resize_cid = cid

        # Set initial zoom
        fig._logo_offset_image.set_zoom(compute_zoom_for_fig(fig))
    except Exception as e:
        print(f"Warning: Could not add logo watermark. {e}")

def plot_pressure_profiles(results: dict, pipeline_config: PipelineConfig,
                          snapshot_times: list = None):
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    times = np.asarray(results['times'])
    psol = results['pressures']
    N = pipeline_config.n_nodes

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325
    L = pipeline_config.length
    
    # Get datetime info for labels
    start_dt = results.get('simulation_start_datetime')
    use_datetime = start_dt is not None
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        if start_dt:
            dt = start_dt + timedelta(seconds=float(times[idx]))
            label = dt.strftime('%Y-%m-%d %H:%M')
        else:
            label = f'{times[idx]/3600:.1f} hr'
        ax.plot(np.linspace(0, L/1000, N), psol[:, idx]/1e5 - 1.01325,
                label=label, color=color, linewidth=2)
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Pressure Profile Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def _convert_times_to_datetime(times_seconds, start_datetime=None):
    """Convert time array in seconds to datetime array."""
    if start_datetime is None:
        # Fallback: use current time as reference
        start_datetime = datetime.now()
    elif isinstance(start_datetime, str):
        # Parse if string
        start_datetime = datetime.fromisoformat(start_datetime.replace(' ', 'T'))
    
    return np.array([start_datetime + timedelta(seconds=float(t)) for t in times_seconds])

def _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10):
    """Configure axis ticks and labels for datetime data."""
    if times_dt is None or len(times_dt) == 0:
        return

    total_ticks = max(2, min(total_ticks, len(times_dt)))
    times_num = mdates.date2num(times_dt)
    tick_positions = np.linspace(times_num[0], times_num[-1], total_ticks)
    tick_labels = []

    for idx, tick in enumerate(tick_positions):
        dt = mdates.num2date(tick)
        if idx == 0 or idx == len(tick_positions) - 1:
            tick_labels.append(dt.strftime('%Y-%m-%d %H:%M'))
        else:
            tick_labels.append(dt.strftime('%H:%M'))

    if axis == 'x':
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', color='white')
        ax.tick_params(axis='x', colors='white')
    else:
        ax.set_yticks(tick_positions)
        ax.set_yticklabels(tick_labels, color='white')
        ax.tick_params(axis='y', colors='white')

def _configure_datetime_index_axis(ax, times_dt, axis='y', total_ticks=10):
    """Configure axis ticks when axis is based on index positions (e.g., heatmaps)."""
    if times_dt is None or len(times_dt) == 0:
        return

    total_ticks = max(2, min(total_ticks, len(times_dt)))
    index_positions = np.linspace(0, len(times_dt) - 1, total_ticks)
    tick_labels = []

    for idx, pos in enumerate(index_positions):
        dt = times_dt[int(round(pos))]
        if idx == 0 or idx == len(index_positions) - 1:
            tick_labels.append(dt.strftime('%Y-%m-%d\n%H:%M'))
        else:
            tick_labels.append(dt.strftime('%H:%M'))

    if axis == 'y':
        ax.set_yticks(index_positions)
        ax.set_yticklabels(tick_labels, color='white')
        ax.tick_params(axis='y', colors='white')
    else:
        ax.set_xticks(index_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', color='white')
        ax.tick_params(axis='x', colors='white')

def plot_pressure_time_series(results: dict, pipeline_config: PipelineConfig):
    times = np.asarray(results['times'], dtype=float)
    psol = results['pressures']
    N = pipeline_config.n_nodes

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325

    start_dt = results.get('simulation_start_datetime')
    use_datetime = start_dt is not None
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(times_dt, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(times_dt, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(times_dt, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
    else:
        x_data = times/3600
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(x_data, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(x_data, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(x_data, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
    
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            if start_dt:
                ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                          label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
            else:
                ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                          label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker at intersection point (only one trip event per simulation)
        if trip_events:
            event = trip_events[0]  # Only take the first (and only) trip event
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325  # Outlet pressure in barg
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            # Find intersection point with outlet pressure curve
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            highlight_color = '#ff6f61'
            accent_color = '#ffccbc'
            ax.axvline(x=x_pos, color=highlight_color, linestyle='-', alpha=0.9, linewidth=2.5)
            ax.annotate('TRIP EVENT', xy=(x_pos, intersection_y),
                       xytext=(12, 12), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=highlight_color,
                                 edgecolor=accent_color, linewidth=0.8, alpha=0.88),
                       arrowprops=dict(arrowstyle='-|>', color=highlight_color, linewidth=1.2, relpos=(0.5, 0.5)),
                       fontsize=9, color='#1a1a1a', fontweight='bold')
    
    ax.legend()
    ax.set_title('Transient Pressure Response', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_pressure_time_series_interactive(results: dict, pipeline_config: PipelineConfig):
    """Interactive pressure time series plot with clickable vertical line markers."""
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    
    start_dt = results.get('simulation_start_datetime')
    
    # Create the base plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_data = times_dt
        ax.plot(times_dt, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color = 'deepskyblue')
        ax.plot(times_dt, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color = 'green')
        ax.plot(times_dt, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color = '#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
        
        def format_time_label(x_pos):
            """Format time for label when using datetime."""
            return x_pos.strftime('%Y-%m-%d %H:%M:%S')
    else:
        x_data = times/3600
        ax.plot(x_data, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color = 'deepskyblue')
        ax.plot(x_data, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color = 'green')
        ax.plot(x_data, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color = '#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
        
        def format_time_label(x_pos):
            """Format time for label when using hours."""
            return f'{x_pos:.2f} hrs'
    
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                      label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker
        if trip_events:
            event = trip_events[0]
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            ax.axvline(x=x_pos, color='red', linestyle='-', alpha=0.8, linewidth=2)
            ax.annotate('!!! TRIP', xy=(x_pos, intersection_y), 
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', color='red'),
                       fontsize=8, color='white', fontweight='bold')
    
    # Interactive functionality setup
    class InteractiveTimeMarkers:
        def __init__(self, figure, axis, x_data_ref, format_func):
            self.fig = figure
            self.ax = axis
            self.x_data = x_data_ref
            self.format_time = format_func
            self.markers = []  # Store (line, text) tuples
            self.add_mode = False  # Toggle for adding markers
            
            # Connect events
            self.fig.canvas.mpl_connect('button_press_event', self.on_click)
            
            # Try both matplotlib and Qt key event handling
            self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
            
            # For Qt backend, also connect to Qt key events
            try:
                if hasattr(self.fig.canvas, 'keyPressEvent'):
                    # Store original keyPressEvent
                    self.original_key_press = self.fig.canvas.keyPressEvent
                    # Override with our handler
                    self.fig.canvas.keyPressEvent = self.qt_key_press_event
                    print("✓ Qt key event handler installed")
            except Exception as e:
                print(f"✗ Could not install Qt key handler: {e}")
            
            # Add instructions to the plot
            self.update_title()
        
        def update_title(self):
            """Update plot title with instructions."""
            base_title = 'Interactive Pressure Time Series'
            mode_status = "ON" if self.add_mode else "OFF"
            instructions = f'A: Toggle Add Mode ({mode_status}) | Click: Add marker when ON | X: Remove last marker'
            full_title = f'{base_title}\n{instructions}'
            self.ax.set_title(full_title, fontweight='bold', color='white', fontsize=10)
            self.fig.canvas.draw()
        
        def on_click(self, event):
            """Handle mouse clicks."""
            if event.inaxes != self.ax or event.button != 1:  # Only left clicks in plot area
                return
            
            # Simple click-to-add when mode is active
            if self.add_mode:
                self.add_marker(event.xdata)
                print(f"Added marker at {self.format_time(event.xdata) if event.xdata else 'unknown position'}")
        
        def add_marker(self, x_pos):
            """Add a vertical line marker at the clicked position."""
            if x_pos is None:
                return
            
            # Create vertical line
            line = self.ax.axvline(x=x_pos, color='orange', linestyle='--', alpha=0.8, 
                                  linewidth=1.5)
            
            # Create time label
            time_str = self.format_time(x_pos)
            text = self.ax.text(x_pos, self.ax.get_ylim()[1] * 0.95, time_str,
                               rotation=90, ha='right', va='top', color='orange',
                               fontsize=8, fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))
            
            # Store marker
            marker_tuple = (line, text)
            self.markers.append(marker_tuple)
            
            print(f"Added time marker at {time_str}")
            self.fig.canvas.draw()
        
        def remove_last_marker(self):
            """Remove the most recently added marker."""
            if self.markers:
                line, text = self.markers.pop()  # Remove last marker
                line.remove()
                text.remove()
                
                print(f"Removed last time marker")
                self.fig.canvas.draw()
            else:
                print("No markers to remove")
        
        def qt_key_press_event(self, event):
            """Handle Qt key press events (for PyQt6 integration)."""
            try:
                # Get the key from Qt event
                from PyQt6.QtCore import Qt
                
                key_text = None
                if event.key() == Qt.Key.Key_A:
                    key_text = 'a'
                elif event.key() == Qt.Key.Key_X:
                    key_text = 'x'
                
                print(f"Qt Key pressed: {event.key()}, mapped to: '{key_text}'")
                
                if key_text:
                    # Create a fake matplotlib event
                    fake_event = type('Event', (), {'key': key_text})()
                    handled = self.on_key_press(fake_event)
                    if handled:
                        return  # Don't call original handler
                
            except Exception as e:
                print(f"Qt key handler error: {e}")
            
            # Call original Qt key handler if we didn't handle it
            if hasattr(self, 'original_key_press'):
                self.original_key_press(event)
        
        def on_key_press(self, event):
            """Handle key press events (matplotlib format)."""
            print(f"Matplotlib Key pressed: '{event.key}'")  # Debug output
            
            # Handle A key to toggle add mode
            if event.key == 'a' or event.key == 'A':
                self.add_mode = not self.add_mode
                mode_text = "ON" if self.add_mode else "OFF"
                print(f"Add mode toggled: {mode_text}")
                self.update_title()
                return True
            
            # Handle X key to remove last marker  
            elif event.key == 'x' or event.key == 'X':
                self.remove_last_marker()
                return True
            
            # Let matplotlib handle other keys normally
            return False
    
    # Create interactive handler
    interactive_handler = InteractiveTimeMarkers(fig, ax, x_data, format_time_label)
    
    # Add initial instructions and focus setup
    print("\n" + "="*60)
    print("INTERACTIVE PLOT LOADED")
    print("="*60)
    print("Instructions:")
    print("• Press 'A' to toggle Add Mode ON/OFF")
    print("• When Add Mode is ON, click anywhere to add time markers") 
    print("• Press 'X' to remove the last added marker")
    print("• Make sure to click on the plot to give it focus first!")
    print("="*60)
    
    # Force the canvas to be focusable and responsive
    try:
        from PyQt6.QtCore import Qt
        fig.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        print("✓ Qt focus policy set to StrongFocus")
    except Exception as e:
        print(f"✗ Could not set Qt focus policy: {e}")
        try:
            fig.canvas.setFocusPolicy(2)  # Fallback: Qt.StrongFocus = 2
            print("✓ Focus policy set (fallback)")
        except:
            print("✗ All focus policy attempts failed")
    
    # Multiple ways to set focus
    def ensure_focus(event):
        """Ensure the canvas has focus for key events."""
        try:
            if hasattr(fig.canvas, 'setFocus'):
                fig.canvas.setFocus()
                print("✓ Focus set via setFocus()")
            if hasattr(fig.canvas, 'get_tk_widget'):
                fig.canvas.get_tk_widget().focus_set()
                print("✓ Focus set via get_tk_widget()")
        except Exception as e:
            print(f"✗ Focus setting failed: {e}")
        print("Plot clicked - attempting to capture key events")
    
    fig.canvas.mpl_connect('button_press_event', ensure_focus)
    
    ax.legend()
    add_logo_watermark(fig)
    plt.tight_layout()
    
    # Try to set initial focus
    try:
        if hasattr(fig.canvas, 'setFocus'):
            fig.canvas.setFocus()
    except:
        pass

def plot_pressure_time_series_interactive_mouse(results: dict, pipeline_config: PipelineConfig):
    """Interactive pressure time series plot using MOUSE BUTTONS (more reliable in GUI)."""
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    
    start_dt = results.get('simulation_start_datetime')
    
    # Create the base plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_data = times_dt
        ax.plot(times_dt, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(times_dt, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(times_dt, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
        
        def format_time_label(x_pos):
            """Format time for label when using datetime."""
            return x_pos.strftime('%Y-%m-%d %H:%M:%S')
    else:
        x_data = times/3600
        ax.plot(x_data, psol[0,:]/1e5 - 1.01325, label='Inlet', linewidth=2, color='deepskyblue')
        ax.plot(x_data, psol[N//2,:]/1e5 - 1.01325, label='Mid-point', linewidth=2, color='green')
        ax.plot(x_data, psol[-1,:]/1e5 - 1.01325, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
        
        def format_time_label(x_pos):
            """Format time for label when using hours."""
            return f'{x_pos:.2f} hrs'
    
    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                      label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker
        if trip_events:
            event = trip_events[0]
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            ax.axvline(x=x_pos, color='red', linestyle='-', alpha=0.8, linewidth=2)
            ax.annotate('!!! TRIP', xy=(x_pos, intersection_y), 
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', color='red'),
                       fontsize=8, color='white', fontweight='bold')
    
    # Mouse-based interactive functionality
    class MouseInteractiveTimeMarkers:
        def __init__(self, figure, axis, format_func):
            self.fig = figure
            self.ax = axis
            self.format_time = format_func
            self.markers = []  # Store (line, text) tuples
            
            # Connect mouse events with debugging
            print(f"Connecting mouse events to canvas: {self.fig.canvas}")
            print(f"Canvas type: {type(self.fig.canvas)}")
            
            try:
                connection_id = self.fig.canvas.mpl_connect('button_press_event', self.on_click)
                print(f"✓ Mouse event connected with ID: {connection_id}")
            except Exception as e:
                print(f"✗ Failed to connect mouse events: {e}")
            
            # Test if canvas supports events
            try:
                # Try connecting a simple test function
                def test_event(event):
                    print(f"TEST EVENT: Any mouse event detected: {event}")
                
                test_id = self.fig.canvas.mpl_connect('motion_notify_event', test_event)
                print(f"✓ Test motion event connected with ID: {test_id}")
                
                # Disconnect test after a moment to avoid spam
                self.fig.canvas.mpl_disconnect(test_id)
                print("✓ Test event disconnected")
                
            except Exception as e:
                print(f"✗ Canvas event testing failed: {e}")
            
            # Set title with instructions
            self.update_title()
        
        def update_title(self):
            """Update plot title with mouse instructions."""
            base_title = 'Interactive Pressure Time Series'
            marker_count = len(self.markers)
            instructions = f'Left Click: Add marker | Right Click: Remove last | Markers: {marker_count}'
            full_title = f'{base_title}\n{instructions}'
            self.ax.set_title(full_title, fontweight='bold', color='white', fontsize=10)
            self.fig.canvas.draw()
        
        def on_click(self, event):
            """Handle mouse clicks with extensive debugging."""
            print(f"\n=== MOUSE EVENT DEBUG ===")
            print(f"Event received: {event}")
            print(f"Event button: {event.button}")
            print(f"Event inaxes: {event.inaxes}")
            print(f"Target axis: {self.ax}")
            print(f"Event x,y: {event.x}, {event.y}")
            print(f"Event xdata,ydata: {event.xdata}, {event.ydata}")
            print(f"Event canvas: {event.canvas}")
            
            # More permissive check - don't require exact axis match
            if event.xdata is None or event.ydata is None:
                print("✗ Click outside plot area (xdata/ydata is None)")
                return
            
            print(f"✓ Valid click detected at data coordinates: x={event.xdata:.3f}, y={event.ydata:.3f}")
            
            if event.button == 1:  # Left click - add marker
                print("→ Processing LEFT CLICK (add marker)")
                self.add_marker(event.xdata)
            elif event.button == 3:  # Right click - remove last marker
                print("→ Processing RIGHT CLICK (remove marker)")
                self.remove_last_marker()
            else:
                print(f"→ Ignoring button {event.button}")
            
            print("=== END MOUSE EVENT ===\n")
        
        def add_marker(self, x_pos):
            """Add a vertical line marker at the clicked position."""
            if x_pos is None:
                return
            
            # Create vertical line
            line = self.ax.axvline(x=x_pos, color='orange', linestyle='--', alpha=0.8, 
                                  linewidth=1.5)
            
            # Create time label
            time_str = self.format_time(x_pos)
            text = self.ax.text(x_pos, self.ax.get_ylim()[1] * 0.95, time_str,
                               rotation=90, ha='right', va='top', color='orange',
                               fontsize=8, fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))
            
            # Store marker
            marker_tuple = (line, text)
            self.markers.append(marker_tuple)
            
            print(f"Added time marker at {time_str}")
            self.update_title()
        
        def remove_last_marker(self):
            """Remove the most recently added marker."""
            if self.markers:
                line, text = self.markers.pop()  # Remove last marker
                line.remove()
                text.remove()
                
                print(f"Removed last time marker")
                self.update_title()
            else:
                print("No markers to remove")
    
    # Create interactive handler
    interactive_handler = MouseInteractiveTimeMarkers(fig, ax, format_time_label)
    
    print("\n" + "="*60)
    print("INTERACTIVE PLOT LOADED (MOUSE MODE)")
    print("="*60)
    print("Instructions:")
    print("• LEFT CLICK anywhere to add time markers")
    print("• RIGHT CLICK to remove the last added marker") 
    print("• No keyboard needed - works reliably in GUI!")
    print("="*60)
    
    ax.legend()
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_pressure_time_series_interactive_simple(results: dict, pipeline_config: PipelineConfig):
    """Interactive pressure time series plot using MATPLOTLIB WIDGETS (most reliable)."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button
    
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    
    start_dt = results.get('simulation_start_datetime')
    use_datetime = start_dt is not None
    times = np.asarray(times, dtype=float)

    inlet_pressures_barg = psol[0, :] / 1e5 - 1.01325
    midpoint_pressures_barg = psol[N // 2, :] / 1e5 - 1.01325
    outlet_pressures_barg = psol[-1, :] / 1e5 - 1.01325
    
    # Create the base plot with extra space for buttons
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111)
    
    if use_datetime:
        from matplotlib import dates as mdates

        times_dt = _convert_times_to_datetime(times, start_dt)
        x_plot = times_dt
        x_axis_values = mdates.date2num(times_dt)
        line_inlet, = ax.plot(x_plot, inlet_pressures_barg, label='Inlet', linewidth=2, color='deepskyblue')
        line_mid,  = ax.plot(x_plot, midpoint_pressures_barg, label='Mid-point', linewidth=2, color='green')
        line_out,  = ax.plot(x_plot, outlet_pressures_barg, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
        
        def format_time_label(x_pos):
            """Format time for label when using datetime."""
            # Handle both datetime objects and numeric values
            if hasattr(x_pos, 'strftime'):
                return x_pos.strftime('%H:%M:%S')
            else:
                # x_pos is numeric (matplotlib date number), convert back to datetime
                from matplotlib.dates import num2date
                try:
                    dt_obj = num2date(x_pos)
                    return dt_obj.strftime('%H:%M:%S')
                except:
                    # Fallback: treat as hours and convert to datetime
                    hours_from_start = x_pos / 3600 if x_pos > 1000 else x_pos
                    dt_obj = start_dt + timedelta(hours=hours_from_start)
                    return dt_obj.strftime('%H:%M:%S')
    else:
        x_axis_values = times / 3600.0
        x_plot = x_axis_values
        line_inlet, = ax.plot(x_plot, inlet_pressures_barg, label='Inlet', linewidth=2, color='deepskyblue')
        line_mid, = ax.plot(x_plot, midpoint_pressures_barg, label='Mid-point', linewidth=2, color='green')
        line_out, = ax.plot(x_plot, outlet_pressures_barg, label='Outlet', linewidth=2, color='#FF9800')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
        
        def format_time_label(x_pos):
            """Format time for label when using hours."""
            total_seconds = float(x_pos) * 3600.0
            hours = int(total_seconds // 3600)
            minutes = int((total_seconds % 3600) // 60)
            seconds = int(total_seconds % 60)
            return f'{hours:02d}:{minutes:02d}:{seconds:02d}'

    ax.set_ylabel('Pressure (barg)', fontweight='bold', color='white')

    series_info = [
        ('Inlet', inlet_pressures_barg, line_inlet.get_color()),
        ('Mid-point', midpoint_pressures_barg, line_mid.get_color()),
        ('Outlet', outlet_pressures_barg, line_out.get_color()),
    ]
    
    # Add HRM trip indicators if available
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip threshold line
        config = results.get('config', {})
        operating = config.get('operating')
        if operating and hasattr(operating, 'hrm_trip_pressure'):
            trip_pressure_barg = (operating.hrm_trip_pressure - 101325) / 1e5
            ax.axhline(y=trip_pressure_barg, color='red', linestyle='--', alpha=0.7, 
                      label=f'HRM Trip Threshold ({trip_pressure_barg:.1f} barg)')
        
        # Add trip event marker
        if trip_events:
            event = trip_events[0]
            outlet_pressures_barg = psol[-1,:]/1e5 - 1.01325
            
            if start_dt:
                event_dt = start_dt + timedelta(seconds=float(event['time']))
                x_pos = event_dt
            else:
                x_pos = event['time'] / 3600
            
            event_time_idx = np.argmin(np.abs(times - event['time']))
            intersection_y = outlet_pressures_barg[event_time_idx]
            
            ax.axvline(x=x_pos, color='red', linestyle='-', alpha=0.8, linewidth=2)
            ax.annotate('!!! TRIP', xy=(x_pos, intersection_y), 
                       xytext=(10, 10), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7),
                       arrowprops=dict(arrowstyle='->', color='red'),
                       fontsize=8, color='white', fontweight='bold')
    
    # Widget-based interactive functionality
    class WidgetTimeMarkers:
        def __init__(self, figure, axis, format_func, x_axis_values, series_info):
            self.fig = figure
            self.ax = axis
            self.format_time = format_func
            self.x_axis_values = np.asarray(x_axis_values, dtype=float)
            self.series_info = series_info
            self.markers = []  # Store marker artist dictionaries
            self.click_mode = True  # True = add, False = click to select

            # Store click position
            self.last_click_x = None

            # Styling constants for cohesive theme
            self.marker_color = '#ffd166'
            self.marker_edge = '#f7b733'
            self.marker_label_style = dict(
                rotation=90,
                ha='right',
                va='top',
                fontsize=9,
                fontweight='bold',
                color='#1b1b1d',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='#fff2cc', edgecolor='#f0ad4e', linewidth=0.8, alpha=0.92)
            )
            self.button_face = '#1c1c1c'
            self.button_hover = '#383838'
            self.button_label_kwargs = dict(fontsize=8, fontweight='bold', color='#fafafa')
            
            # Connect click event to capture position
            self.fig.canvas.mpl_connect('button_press_event', self.on_click)
            
            # Create buttons at bottom
            self.create_buttons()
            
            # Set title with instructions
            self.update_title()
        
        def create_buttons(self):
            """Create matplotlib widget buttons."""
            # Adjust main plot to make room for buttons
            plt.subplots_adjust(bottom=0.18)

            button_kwargs = dict(color=self.button_face, hovercolor=self.button_hover)

            # Add marker button
            ax_add = plt.axes([0.24, 0.035, 0.16, 0.06])
            self.btn_add = Button(ax_add, 'ADD MARKER', **button_kwargs)
            self.btn_add.on_clicked(self.add_marker_at_click)
            self.btn_add.label.set(**self.button_label_kwargs)

            # Remove last button
            ax_remove = plt.axes([0.6, 0.035, 0.16, 0.06])
            self.btn_remove = Button(ax_remove, 'REMOVE LAST', **button_kwargs)
            self.btn_remove.on_clicked(self.remove_last_marker)
            self.btn_remove.label.set(**self.button_label_kwargs)

        def update_title(self):
            """Update plot title with instructions."""
            base_title = 'Interactive Pressure Time Series'
            marker_count = len(self.markers)
            instructions = f'Click on plot, then use buttons below | Markers: {marker_count}'
            full_title = f'{base_title}\n{instructions}'
            self.ax.set_title(full_title, fontweight='bold', color='white', fontsize=10)
            self.fig.canvas.draw()
        
        def on_click(self, event):
            """Capture click position."""
            if event.inaxes == self.ax and event.xdata is not None:
                self.last_click_x = event.xdata
                print(f"Click position captured: x={event.xdata:.3f}")
                print("→ Now click 'Add Marker' button to place marker here")
        
        def add_marker_at_click(self, event):
            """Add marker at last clicked position."""
            if self.last_click_x is None:
                print("✗ No click position recorded. Click on the plot first!")
                return
            
            self.add_marker(self.last_click_x)
            self.last_click_x = None  # Reset
        
        def add_marker(self, x_pos):
            """Add a vertical line marker at the specified position."""
            if x_pos is None:
                return

            # Create vertical line
            line = self.ax.axvline(x=x_pos, color=self.marker_color, linestyle='-', alpha=0.9,
                                  linewidth=2.0)
            # Add subtle outline for visibility on dark backgrounds
            outline = self.ax.axvline(x=x_pos, color=self.marker_edge, linestyle='--', alpha=0.4,
                                      linewidth=1.2)
            
            # Create time label
            time_str = self.format_time(x_pos)
            y_max = self.ax.get_ylim()[1]
            text = self.ax.text(x_pos, y_max * 0.96, time_str, **self.marker_label_style)
            
            # Determine nearest time index for the selected position
            idx = self._get_index_for_x(x_pos)

            point_artists = []
            value_labels = []
            for label, series_data, color in self.series_info:
                y_val = float(series_data[idx])
                point, = self.ax.plot([x_pos], [y_val], marker='o', markersize=5,
                                      color=color, alpha=0.95, zorder=6)
                value_annotation = self.ax.annotate(
                    f"{label}: {y_val:.2f} barg",
                    xy=(x_pos, y_val),
                    xytext=(6, 5), textcoords='offset points',
                    color=color, fontsize=8, fontweight='bold', ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='#1f1f1f', edgecolor=color,
                              linewidth=0.6, alpha=0.85)
                )
                point_artists.append(point)
                value_labels.append(value_annotation)

            # Store marker
            marker_artists = {
                'vline': line,
                'outline': outline,
                'time_label': text,
                'points': point_artists,
                'value_labels': value_labels
            }
            self.markers.append(marker_artists)

            print(f"✓ Added time marker at {time_str}")
            self.update_title()

        def remove_last_marker(self, event):
            """Remove the most recently added marker."""
            if self.markers:
                marker = self.markers.pop()  # Remove last marker
                marker['vline'].remove()
                marker['outline'].remove()
                marker['time_label'].remove()
                for point in marker['points']:
                    point.remove()
                for annotation in marker['value_labels']:
                    annotation.remove()

                print(f"✓ Removed last time marker")
                self.update_title()
            else:
                print("✗ No markers to remove")

        def _get_index_for_x(self, x_pos):
            """Return index in times array closest to the selected x-position."""
            x_value = float(x_pos)
            idx = int(np.argmin(np.abs(self.x_axis_values - x_value)))
            return idx

    # Create interactive handler
    interactive_handler = WidgetTimeMarkers(
        fig,
        ax,
        format_time_label,
        x_axis_values,
        series_info
    )

    # Preserve reference on the figure to prevent garbage collection of callbacks
    fig._widget_time_markers_handler = interactive_handler
    
    print("\n" + "="*60)
    print("INTERACTIVE PLOT LOADED (BUTTON MODE)")
    print("="*60)
    print("Instructions:")
    print("• CLICK anywhere on the plot to select position")
    print("• CLICK 'Add Marker' button to place marker at that position") 
    print("• CLICK 'Remove Last' button to remove the most recent marker")
    print("• Uses matplotlib widgets - guaranteed to work!")
    print("="*60)
    
    ax.legend()
    add_logo_watermark(fig)

def plot_mass_flow_profiles(results: dict, pipeline_config: PipelineConfig,
                            snapshot_times: list = None):
    """
    Plot mass flow rate evolution along pipeline at different times.
    Similar to pressure profiles but for mass flow.
    """
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    
    times = results['times']
    msol = results['mass_flows']
    nM = pipeline_config.n_nodes - 1
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Create distance array for segment midpoints
    x_segments_km = (np.arange(nM) + 0.5) * dx / 1000.0
    
    # Get datetime info for labels
    start_dt = results.get('simulation_start_datetime')
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        if start_dt:
            dt = start_dt + timedelta(seconds=float(times[idx]))
            label = dt.strftime('%Y-%m-%d %H:%M')
        else:
            label = f'{times[idx]/3600:.1f} hr'
        ax.plot(x_segments_km, msol[:, idx] * 3600,
                label=label, color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Mass Flow Rate (kg/h)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Mass Flow Rate Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_temperature_profile(results: dict, pipeline_config: PipelineConfig):
    """
    Plot temperature distribution along pipeline.
    Shows inlet, outlet, and time-averaged temperature profiles.
    """
    times = results['times']
    boundary_conditions = results['boundaries']
    L = pipeline_config.length
    N = pipeline_config.n_nodes
    
    # Create distance array
    x_nodes_km = np.linspace(0, L/1000, N)
    
    # Get boundary temperatures at different times
    t_plot = np.linspace(0, times[-1], 10)
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(t_plot))
    
    for t, color in zip(t_plot, colors):
        T_in = boundary_conditions.Tinlet_func(t)
        T_out = boundary_conditions.Toutlet_func(t)
        # Learned temperature profile (non-linear)
        x_nodes_m = x_nodes_km * 1000  # Convert to meters
        T_profile = temperature_profile(x_nodes_m, 0, L, T_in, T_out)
        ax.plot(x_nodes_km, T_profile - 273.15,
                label=f'{t/3600:.1f} hr', color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Temperature (°C)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Temperature Profile Along Pipeline', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_density_profiles(results: dict, pipeline_config: PipelineConfig,
                         snapshot_times: list = None):
    """
    Plot density evolution along pipeline at different times.
    Similar to pressure profiles but for density.
    """
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    
    times = results['times']
    psol = results['pressures']
    boundary_conditions = results['boundaries']
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    
    # Get property function from results
    rho_func = results['functions']['rho']
    
    # Create distance array
    x_nodes_km = np.linspace(0, L/1000, N)
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        t_current = times[idx]
        
        # Get temperature profile at this time
        T_in = boundary_conditions.Tinlet_func(t_current)
        T_out = boundary_conditions.Toutlet_func(t_current)
        x_nodes = np.linspace(0, L, N)
        T_nodes = temperature_profile(x_nodes, 0, L, T_in, T_out)
        
        # Compute density at each node
        rho_profile = np.array([rho_func(psol[i, idx], T_nodes[i]) for i in range(N)])
        
        ax.plot(x_nodes_km, rho_profile,
                label=f'{t_current/3600:.1f} hr', color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Density (kg/m³)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Density Profile Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_viscosity_profiles(results: dict, pipeline_config: PipelineConfig,
                            snapshot_times: list = None):
    """
    Plot viscosity evolution along pipeline at different times.
    Similar to pressure profiles but for viscosity.
    """
    if snapshot_times is None:
        t_end = results['times'][-1]
        snapshot_times = np.linspace(0, t_end, 10)
    
    times = results['times']
    psol = results['pressures']
    boundary_conditions = results['boundaries']
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    
    # Get viscosity function from fluid config (stored in results)
    fluid_config = results['config']['fluid']
    viscosity_func = fluid_config.viscosity_func
    
    # Create distance array
    x_nodes_km = np.linspace(0, L/1000, N)
    
    fig, ax = plt.subplots(figsize=(10,6))
    colors = sns.color_palette("mako", len(snapshot_times))
    
    for tt, color in zip(snapshot_times, colors):
        idx = np.argmin(np.abs(times - tt))
        t_current = times[idx]
        
        # Get temperature profile at this time
        T_in = boundary_conditions.Tinlet_func(t_current)
        T_out = boundary_conditions.Toutlet_func(t_current)
        x_nodes = np.linspace(0, L, N)
        T_nodes = temperature_profile(x_nodes, 0, L, T_in, T_out)
        
        # Compute viscosity at each node
        viscosity_profile = np.array([viscosity_func(psol[i, idx], T_nodes[i]) for i in range(N)])
        
        # Convert to microPascal·seconds for readability
        viscosity_profile_uPas = viscosity_profile * 1e6
        
        ax.plot(x_nodes_km, viscosity_profile_uPas,
                label=f'{t_current/3600:.1f} hr', color=color, linewidth=2)
    
    ax.set_xlabel('Distance (km)', fontweight='bold', color='white')
    ax.set_ylabel('Viscosity (μPa·s)', fontweight='bold', color='white')
    ax.legend()
    ax.set_title('Viscosity Profile Evolution', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_boundary_flows(results: dict):
    """
    Plots mass flow boundary conditions over time.
    """
    times = results['times']
    msol = results['mass_flows']
    boundary_conditions = results['boundaries']
    t_end = times[-1]
    
    # Convert times to datetime if available
    start_dt = results.get('simulation_start_datetime')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Mass Flow
    t_plot = np.linspace(0, t_end, 500)
    m_in_plot = np.array([boundary_conditions.inlet_flow_func(t) for t in t_plot])
    m_out_plot = np.array([boundary_conditions.outlet_flow_func(t) for t in t_plot])
    
    if start_dt:
        t_plot_dt = _convert_times_to_datetime(t_plot, start_dt)
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_plot = t_plot_dt
        x_times = times_dt
        x_label = 'Date/Time'
    else:
        x_plot = t_plot/3600
        x_times = times/3600
        x_label = 'Time (hours)'
    
    ax.plot(x_plot, m_in_plot * 3600, label='Inlet Flow (Prescribed)',
            color='#00baff', linestyle='--', linewidth=2.5)
    ax.plot(x_plot, m_out_plot * 3600, label='Outlet Flow (Prescribed)',
            color='#ff5c5c', linestyle='--', linewidth=2.5)
    ax.plot(x_times, msol[0, :] * 3600, label='Inlet Segment Flow (Model)',
            color='#00baff', linewidth=2, alpha=0.7)
    ax.plot(x_times, msol[-1, :] * 3600, label='Outlet Segment Flow (Model)',
            color='#ff5c5c', linewidth=2, alpha=0.7)
    ax.set_xlabel(x_label, fontweight='bold', color='white')
    ax.set_ylabel('Mass Flow Rate (kg/h)', fontweight='bold', color='white')
    
    # Format datetime axis if using datetime
    if start_dt:
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=8)
    
    ax.legend()
    ax.set_title('Boundary Mass Flow Rates', fontweight='bold', color='white')
    
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_boundary_temps(results: dict):
    """
    Plots temperature boundary conditions over time with matching color scheme.
    """
    times = results['times']
    boundary_conditions = results['boundaries']
    t_end = times[-1]
    
    # Convert times to datetime if available
    start_dt = results.get('simulation_start_datetime')
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Temperature - use same colors as flows for consistency
    t_plot = np.linspace(0, t_end, 500)
    T_in_plot = np.array([boundary_conditions.Tinlet_func(t) for t in t_plot])
    T_out_plot = np.array([boundary_conditions.Toutlet_func(t) for t in t_plot])
    
    if start_dt:
        t_plot_dt = _convert_times_to_datetime(t_plot, start_dt)
        x_plot = t_plot_dt
        x_label = 'Date/Time'
    else:
        x_plot = t_plot/3600
        x_label = 'Time (hours)'
    
    ax.plot(x_plot, T_in_plot - 273.15, label='Inlet Temperature',
            color='#00baff', linestyle='--', linewidth=2.5)
    ax.plot(x_plot, T_out_plot - 273.15, label='Outlet Temperature',
            color='#ff5c5c', linestyle='--', linewidth=2.5)
    ax.set_xlabel(x_label, fontweight='bold', color='white')
    ax.set_ylabel('Temperature (°C)', fontweight='bold', color='white')
    
    # Format datetime axis if using datetime
    if start_dt:
        _configure_datetime_axis(ax, t_plot_dt, axis='x', total_ticks=8)
    
    ax.legend()
    ax.set_title('Boundary Temperatures', fontweight='bold', color='white')
    
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_boundary_flows_and_temps(results: dict):
    """
    Plots both flow and temperature boundary conditions (combined for backward compatibility).
    """
    plot_boundary_flows(results)
    plot_boundary_temps(results)

def plot_mass_flow_heatmap(results: dict, pipeline_config: PipelineConfig):
    times = results['times']
    msol = results['mass_flows']
    nM = pipeline_config.n_nodes - 1
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Create x-axis labels for segment midpoints
    x_mids_km = (np.arange(nM) + 0.5) * dx / 1000.0
    
    fig, ax = plt.subplots(figsize=(12,8))
    
    # We need to average time steps for a cleaner heatmap if too many
    n_times_max = 500
    n_nodes_max = 200
    
    t_plot = results['times']
    Z_plot = msol.T # Transpose to [time, space]
    
    if len(t_plot) > n_times_max:
        indices_t = np.linspace(0, len(t_plot) - 1, n_times_max).astype(int)
        t_plot = t_plot[indices_t]
        Z_plot = Z_plot[indices_t, :]
        
    if nM > n_nodes_max:
        indices_x = np.linspace(0, nM - 1, n_nodes_max).astype(int)
        x_plot_km = x_mids_km[indices_x]
        Z_plot = Z_plot[:, indices_x]
    else:
        x_plot_km = x_mids_km

    
    # Get datetime info for y-axis labels
    start_dt = results.get('simulation_start_datetime')
    
    # Create y-axis labels
    if start_dt:
        y_times = np.linspace(t_plot[0], t_plot[-1], 10)
        y_datetimes = _convert_times_to_datetime(y_times, start_dt)
        y_labels = [dt.strftime('%Y-%m-%d\n%H:%M') for dt in y_datetimes]
        y_label = 'Date/Time'
    else:
        y_labels = np.linspace(t_plot[0], t_plot[-1], 10) / 3600
        y_labels = np.round(y_labels, 1).astype(str)
        y_label = 'Time (hours)'
    y_ticks = np.linspace(0, len(t_plot) - 1, 10)
    
    # Create x-axis labels in km
    x_labels = np.linspace(x_plot_km[0], x_plot_km[-1], 10)
    x_ticks = np.linspace(0, len(x_plot_km) - 1, 10)

    sns.heatmap(Z_plot * 3600, cmap='mako', 
                cbar_kws={'label': 'Mass Flow Rate (kg/h)'}, 
                ax=ax,
                xticklabels=np.round(x_labels, 1).astype(str),
                yticklabels=y_labels
                )
    
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xlabel('Distance Along Pipeline (km)', fontweight='bold', color='white')
    ax.set_ylabel(y_label, fontweight='bold', color='white')
    ax.set_title('Mass Flow Rate Evolution (Heatmap)', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_line_pack(results: dict):
    times = results['times']
    pack = results['line_pack']
    
    start_dt = results.get('simulation_start_datetime')
    
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(times_dt, pack/1000, linewidth=2, color='#ffcc00')
        ax.set_xlabel('Date/Time', fontweight='bold', color='white')
        _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=10)
    else:
        x_data = times/3600
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(x_data, pack/1000, linewidth=2, color='#ffcc00')
        ax.set_xlabel('Time (hours)', fontweight='bold', color='white')
        ax.tick_params(axis='x', colors='white')
    ax.set_ylabel('Line Pack (tonnes)', fontweight='bold', color='white')
    
    ax.set_title('Total Pipeline Inventory (Line Pack)', fontweight='bold', color='white')
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_mass_conservation(results: dict):
    times = results.get('times', np.array([]))
    conservation = results.get('conservation', {})

    if times is None or len(times) == 0:
        print("Warning: plot_mass_conservation called with empty times; skipping plot.")
        return

    # Use get(...) with fallbacks so plotting never KeyErrors
    pack_rate = np.asarray(conservation.get('pack_rate', np.zeros_like(times)))
    net_flow  = np.asarray(conservation.get('net_flow', np.zeros_like(times)))
    error     = np.asarray(conservation.get('error', np.zeros_like(times)))
    relative_error = np.asarray(conservation.get('relative_error', np.zeros_like(times)))

    # If any key was missing, log a visible message
    missing = [k for k in ('pack_rate','net_flow','error','relative_error') if k not in conservation]
    if missing:
        print(f"Warning: plot_mass_conservation: missing keys in conservation: {missing}. Using fallbacks (zeros).")

    # Ensure shapes match
    def ensure_len(a):
        a = np.asarray(a)
        if a.shape != times.shape:
            return np.resize(a, times.shape)
        return a
    pack_rate = ensure_len(pack_rate)
    net_flow = ensure_len(net_flow)
    error = ensure_len(error)
    relative_error = ensure_len(relative_error)

    # Convert times to datetime if available
    start_dt = results.get('simulation_start_datetime')
    if start_dt:
        times_dt = _convert_times_to_datetime(times, start_dt)
        x_data = times_dt
        x_label = 'Date/Time'
    else:
        x_data = times/3600
        x_label = 'Time (hours)'

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(x_data, pack_rate, label='d(Line Pack)/dt', linewidth=2)
    axes[0].plot(x_data, net_flow, label='ṁ_in - ṁ_out', linestyle='--', linewidth=2)
    axes[0].set_ylabel('Mass Rate (kg/s)', fontweight='bold', color='white')
    axes[0].legend()
    axes[0].set_title('Mass Conservation Components', fontweight='bold', color='white')

    axes[1].plot(x_data, error, color='#ff5c5c', linewidth=2)
    axes[1].set_ylabel('Absolute Error (kg/s)', fontweight='bold', color='white')
    axes[1].set_title('Mass Conservation Error', fontweight='bold', color='white')

    axes[2].plot(x_data, relative_error, color='#ffcc00', linewidth=2)
    axes[2].set_xlabel(x_label, fontweight='bold', color='white')
    axes[2].set_ylabel('Relative Error (%)', fontweight='bold', color='white')
    axes[2].set_title('Relative Mass Conservation Error', fontweight='bold', color='white')
    
    # Format datetime axis if using datetime
    if start_dt:
        for ax in axes:
            _configure_datetime_axis(ax, times_dt, axis='x', total_ticks=8)

    # Make y-limits sensible: center around zero if values are small, otherwise auto
    finite_rel = relative_error[np.isfinite(relative_error)]
    if finite_rel.size:
        max_abs = max(1.0, np.nanmax(np.abs(finite_rel)))
        axes[2].set_ylim(-0.05*max_abs, 0.05*max_abs) if max_abs <= 5 else None
    else:
        axes[2].set_ylim(-5, 5)

    add_logo_watermark(fig)
    plt.tight_layout()

def plot_pressure_heatmap(results: dict, pipeline_config: PipelineConfig):
    """
    Plot 2D pressure heatmap showing pressure evolution in space and time.
    """
    times = results['times']
    psol = results['pressures']
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Create x-axis labels for nodes
    x_nodes_km = np.arange(N) * dx / 1000.0
    
    fig, ax = plt.subplots(figsize=(12,8))
    
    # Downsample if needed for cleaner visualization
    n_times_max = 500
    n_nodes_max = 200
    
    t_plot = results['times']
    Z_plot = (psol / 1e5 - 1.01325).T  # Convert to barg and transpose to [time, space]
    
    if len(t_plot) > n_times_max:
        indices_t = np.linspace(0, len(t_plot) - 1, n_times_max).astype(int)
        t_plot = t_plot[indices_t]
        Z_plot = Z_plot[indices_t, :]
        
    if N > n_nodes_max:
        indices_x = np.linspace(0, N - 1, n_nodes_max).astype(int)
        x_plot_km = x_nodes_km[indices_x]
        Z_plot = Z_plot[:, indices_x]
    else:
        x_plot_km = x_nodes_km
    
    # Get datetime info for y-axis labels
    start_dt = results.get('simulation_start_datetime')
    
    # Create y-axis labels
    if start_dt:
        y_times = np.linspace(t_plot[0], t_plot[-1], 10)
        y_datetimes = _convert_times_to_datetime(y_times, start_dt)
        y_labels = [dt.strftime('%Y-%m-%d\n%H:%M') for dt in y_datetimes]
        y_label = 'Date/Time'
    else:
        y_labels = np.linspace(t_plot[0], t_plot[-1], 10) / 3600
        y_labels = np.round(y_labels, 1).astype(str)
        y_label = 'Time (hours)'
    y_ticks = np.linspace(0, len(t_plot) - 1, 10)
    
    # Create x-axis labels in km
    x_labels = np.linspace(x_plot_km[0], x_plot_km[-1], 10)
    x_ticks = np.linspace(0, len(x_plot_km) - 1, 10)

    sns.heatmap(Z_plot, cmap='mako', 
                cbar_kws={'label': 'Pressure (barg)'}, 
                ax=ax,
                xticklabels=np.round(x_labels, 1).astype(str),
                yticklabels=y_labels
                )
    
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xlabel('Distance Along Pipeline (km)', fontweight='bold', color='white')
    ax.set_ylabel(y_label, fontweight='bold', color='white')
    ax.set_title('Pressure Evolution (Heatmap)', fontweight='bold', color='white')
    
    # Add HRM trip indicator if available (only one trip event per simulation)
    trip_events = results.get('trip_events', [])
    if trip_events:
        # Add trip event marker as horizontal line on the heatmap
        event = trip_events[0]  # Only take the first (and only) trip event
        event_time = event['time']
        time_idx = np.argmin(np.abs(t_plot - event_time))
        
        ax.axhline(y=time_idx, color='red', linestyle='-', alpha=0.9, linewidth=3)
        # Add text annotation at the right edge
        ax.text(len(x_plot_km)-1, time_idx, '!!! TRIP', 
               ha='right', va='center', fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.8),
               color='white')
    
    add_logo_watermark(fig)
    plt.tight_layout()

def plot_elevation_profile(results: dict, pipeline_config: PipelineConfig):
    """
    Plot pipeline elevation profile (elevation vs distance).
    """
    N = pipeline_config.n_nodes
    L = pipeline_config.length
    dx = pipeline_config.dx
    
    # Use .dz property which returns array (from CSV or uniform fallback)
    dz = pipeline_config.dz  # Always returns array of length n_nodes-1
    
    # Create distance array
    x_km = np.linspace(0, L/1000.0, N)
    
    # Calculate cumulative elevation from dz array
    z_cumulative = np.zeros(N)
    z_cumulative[1:] = np.cumsum(dz)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.fill_between(x_km, z_cumulative, alpha=0.3, color='#8B4513')
    ax.plot(x_km, z_cumulative, linewidth=2.5, color='#00baff', label='Elevation Profile')
    ax.set_xlabel('Distance Along Pipeline (km)', fontweight='bold', color='white')
    ax.set_ylabel('Elevation (m)', fontweight='bold', color='white')
    ax.set_title('Pipeline Elevation Profile', fontweight='bold', color='white')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    add_logo_watermark(fig)
    plt.tight_layout()

def generate_all_plots(results: dict):
    """
    Generates and shows all standard plots for a simulation result.
    """
    print("\n" + "="*80)
    print("PLOT GENERATION")
    print("="*80)
    
    # Get config objects from results
    pipeline_config = results['config']['pipeline']

    plot_pressure_profiles(results, pipeline_config)
    plot_pressure_time_series(results, pipeline_config)
    plot_pressure_heatmap(results, pipeline_config)
    plot_mass_flow_profiles(results, pipeline_config)
    plot_temperature_profile(results, pipeline_config)
    plot_density_profiles(results, pipeline_config)
    plot_viscosity_profiles(results, pipeline_config)
    plot_boundary_flows(results)
    plot_boundary_temps(results)
    plot_mass_flow_heatmap(results, pipeline_config)
    plot_line_pack(results)
    plot_elevation_profile(results, pipeline_config)
    plot_mass_conservation(results)

    plt.show()
    print("All plots generated.")
