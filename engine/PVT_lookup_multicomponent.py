"""
==================================================================================
MULTI-COMPONENT GAS PROPERTY LOOKUP TABLE GENERATOR
==================================================================================

Standalone script to pre-compute gas properties (density, viscosity) over
operational pressure and temperature ranges for multi-component gas mixtures.
Generates NPZ files that can be loaded by the main pipeline simulation.

Uses CoolProp HEOS backend for accurate mixture property calculations.

AUTHOR: ISG HRM TECH-PUITS ZARITA Salah Eddine
DATE: November 2025
==================================================================================
"""

import numpy as np
import plotly.graph_objects as go
from plotly.offline import plot
import base64
from CoolProp import AbstractState, CoolProp as CP
from scipy.interpolate import RegularGridInterpolator
import json
import time
import os
from dataclasses import dataclass
from typing import Tuple, Dict, Any
from multiprocessing import Pool, cpu_count
from functools import partial

def build_heos_mix_string(comp_dict):
    """
    Build a valid HEOS mixture string directly from canonical CoolProp component names.
    Returns: (mix_string, mole_fraction_list)
    """
    if not comp_dict:
        raise ValueError("Empty composition dictionary supplied.")

    # Normalize mole fractions & remove zeros
    total = sum(comp_dict.values())
    mole_fracs = {k: v / total for k, v in comp_dict.items() if v > 0}
    mix_string = "&".join(mole_fracs.keys())
    return mix_string, list(mole_fracs.values())


def compute_props_heos(comp_dict, T, P):
    """
    Compute density, (∂ρ/∂P)|T, and viscosity using HEOS backend only (no finite diff).
    - comp_dict: {canonical_name: mole_fraction}
    - T [K], P [Pa]
    """
    mix_string, mole_fracs = build_heos_mix_string(comp_dict)

    # Create HEOS mixture state
    state = AbstractState("HEOS", mix_string)
    state.set_mole_fractions(mole_fracs)

    # Update state with temperature and pressure
    state.update(CP.PT_INPUTS, P, T)

    # --- CoolProp native properties ---
    rho = state.rhomass()  # [kg/m³]
    drhodP = state.first_partial_deriv(CP.iDmass, CP.iP, CP.iT)  # (∂ρ/∂P)|T [kg/m³/Pa]
    mu = state.viscosity()  # [Pa·s]

    # Compressibility factor
    R = CP.PropsSI('GAS_CONSTANT', 'Methane')  # Universal constant
    M = state.molar_mass()  # [kg/mol]
    R_specific = R / M
    z_factor = P / (rho * R_specific * T)

    return {
        "mix_string": "HEOS::" + mix_string,
        "mole_fractions": mole_fracs,
        "T_K": T,
        "P_Pa": P,
        "density_kg_m3": rho,
        "drhodP_kg_m3_per_Pa": drhodP,
        "viscosity_Pa_s": mu,
        "z_factor": z_factor
    }


def _compute_pressure_slice(args):
    """
    Worker function to compute all properties for a single pressure across all temperatures.
    This is designed to be called in parallel processes.
    
    Returns: (i, rho_row, visc_row, drhodp_row, z_row, failed_count)
    """
    i, P, T_grid, comp_dict = args
    
    nT = len(T_grid)
    rho_row = np.full(nT, np.nan)
    visc_row = np.full(nT, np.nan)
    drhodp_row = np.full(nT, np.nan)
    z_row = np.full(nT, np.nan)
    failed = 0
    
    try:
        # Create state ONCE for this pressure
        mix_string, mole_fracs = build_heos_mix_string(comp_dict)
        state = AbstractState("HEOS", mix_string)
        state.set_mole_fractions(mole_fracs)
        
        # Get universal gas constant and molar mass (constant for mixture)
        R = CP.PropsSI('GAS_CONSTANT', 'Methane')
        M = state.molar_mass()
        R_specific = R / M
        
        # Loop over all temperatures, reusing the same state object
        for j, T in enumerate(T_grid):
            try:
                # Update state to new (P, T)
                state.update(CP.PT_INPUTS, P, T)
                
                # Get properties
                rho_row[j] = state.rhomass()
                visc_row[j] = state.viscosity()
                drhodp_row[j] = state.first_partial_deriv(CP.iDmass, CP.iP, CP.iT)
                z_row[j] = P / (rho_row[j] * R_specific * T)
                
            except Exception:
                failed += 1
                # Keep as NaN
                
    except Exception as e:
        # If we can't even create the state, all points fail
        failed = nT
    
    return (i, rho_row, visc_row, drhodp_row, z_row, failed)


@dataclass
class LookupTableConfig:
    """Configuration for lookup table generation"""
    composition: Dict[str, float]  # Component: mole fraction
    p_min: float          # Minimum pressure [Pa]
    p_max: float          # Maximum pressure [Pa]  
    T_min: float          # Minimum temperature [K]
    T_max: float          # Maximum temperature [K]
    nP: int               # Number of pressure points
    nT: int               # Number of temperature points
    output_dir: str       # Output directory for files


class MultiComponentGasPropertyTableGenerator:
    """
    Generates lookup tables for multi-component gas mixture properties using CoolProp HEOS.
    """
    
    def __init__(self, config: LookupTableConfig):
        self.config = config
        self.composition = config.composition
        
        # Create mixture name for identification
        self.mixture_name = self._create_mixture_name()
        
        # Create output directory if it doesn't exist
        os.makedirs(config.output_dir, exist_ok=True)
        
        # Initialize grids
        self.P_grid = np.linspace(config.p_min, config.p_max, config.nP)
        self.T_grid = np.linspace(config.T_min, config.T_max, config.nT)
        
        # Initialize property arrays
        self.rho_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        self.viscosity_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        self.drho_dp_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        self.z_factor_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        
        # Statistics
        self.computation_time = 0.0
        self.failed_points = 0
        self.total_points = config.nP * config.nT

        # Logo configuration
        self.logo_path = "assets/In-Salah-Gas-Bordered.png"
        self.logo_scale_coef = 0.3

    def _create_mixture_name(self) -> str:
        """Create a descriptive name for the mixture"""
        # Get top 3 components by mole fraction
        sorted_comps = sorted(self.composition.items(), key=lambda x: x[1], reverse=True)
        top_comps = sorted_comps[:3]
        name_parts = [f"{comp}_{frac:.1%}" for comp, frac in top_comps]
        return "_".join(name_parts).replace("%", "pct")

    def encode_logo_to_base64(self):
        """Encode logo image to base64 for embedding in Plotly."""
        try:
            with open(self.logo_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode()
            return f"data:image/png;base64,{encoded_string}"
        except FileNotFoundError:
            print(f"Warning: Logo file not found at {self.logo_path}")
            return None
        except Exception as e:
            print(f"Warning: Could not load logo: {e}")
            return None

    def compute_properties_at_point(self, P: float, T: float) -> Tuple[float, float, float, float]:
        """
        Compute all gas properties at a single (P, T) point using HEOS mixture model.
        
        Returns:
            rho: Density [kg/m³]
            viscosity: Dynamic viscosity [Pa·s] 
            drho_dp: Density derivative w.r.t pressure [kg/m³/Pa]
            z_factor: Compressibility factor [-]
        """
        try:
            props = compute_props_heos(self.composition, T, P)
            return (props['density_kg_m3'], 
                    props['viscosity_Pa_s'], 
                    props['drhodP_kg_m3_per_Pa'],
                    props['z_factor'])
            
        except Exception as e:
            # Return NaN for failed computations
            print(f"  Warning: Failed at P={P/1e5:.1f} bar, T={T:.1f} K: {str(e)}")
            return np.nan, np.nan, np.nan, np.nan

    def fill_property_grids(self, use_parallel=True, n_processes=None):
        """
        Fill all property grids by computing at each (P, T) point.
        
        Parameters
        ----------
        use_parallel : bool
            Use parallel processing (default: True)
        n_processes : int or None
            Number of processes to use. None = use all available CPUs
        """
        print(f"Computing properties for {self.total_points} points...")
        print(f"Pressure range: {self.config.p_min/1e5:.1f} - {self.config.p_max/1e5:.1f} bar")
        print(f"Temperature range: {self.config.T_min:.1f} - {self.config.T_max:.1f} K")
        print(f"Mixture composition:")
        for comp, frac in sorted(self.composition.items(), key=lambda x: x[1], reverse=True):
            if frac > 0:
                print(f"  {comp}: {frac:.4%}")
        
        start_time = time.time()
        
        if use_parallel:
            # Determine number of processes
            if n_processes is None:
                n_processes = max(1, cpu_count() - 1)  # Leave one core free
            
            print(f"\nUsing parallel processing with {n_processes} processes...")
            
            # Prepare arguments for each pressure level
            args_list = [(i, P, self.T_grid, self.composition) 
                        for i, P in enumerate(self.P_grid)]
            
            # Process in parallel
            with Pool(processes=n_processes) as pool:
                results = []
                for i, result in enumerate(pool.imap(_compute_pressure_slice, args_list)):
                    results.append(result)
                    # Print progress every 10% or so
                    if (i + 1) % max(1, len(args_list) // 10) == 0:
                        print(f"Progress: {i+1}/{len(args_list)} pressure levels "
                              f"({(i+1)/len(args_list)*100:.1f}%)")
            
            # Unpack results
            for i, rho_row, visc_row, drhodp_row, z_row, failed in results:
                self.rho_grid[i, :] = rho_row
                self.viscosity_grid[i, :] = visc_row
                self.drho_dp_grid[i, :] = drhodp_row
                self.z_factor_grid[i, :] = z_row
                self.failed_points += failed
                
        else:
            # Sequential processing (fallback)
            print("\nUsing sequential processing...")
            for i, P in enumerate(self.P_grid):
                if (i + 1) % max(1, self.config.nP // 10) == 0:
                    print(f"Progress: {i+1}/{self.config.nP} pressure points "
                          f"({(i+1)/self.config.nP*100:.1f}%)")
                
                _, rho_row, visc_row, drhodp_row, z_row, failed = \
                    _compute_pressure_slice((i, P, self.T_grid, self.composition))
                
                self.rho_grid[i, :] = rho_row
                self.viscosity_grid[i, :] = visc_row
                self.drho_dp_grid[i, :] = drhodp_row
                self.z_factor_grid[i, :] = z_row
                self.failed_points += failed

        self.computation_time = time.time() - start_time
        print(f"\nComputation completed in {self.computation_time:.1f} seconds")
        print(f"Average: {self.computation_time/self.total_points*1000:.2f} ms per point")

    def handle_invalid_points(self):
        """Fill NaN points using nearest neighbor interpolation."""
        from scipy import ndimage
        
        print(f"Handling {self.failed_points} invalid points...")
        
        grids_to_fix = [
            self.rho_grid, 
            self.viscosity_grid, 
            self.drho_dp_grid, 
            self.z_factor_grid
        ]
        
        for grid in grids_to_fix:
            if np.isnan(grid).any():
                valid_mask = np.isfinite(grid)
                if np.any(valid_mask):
                    coords = ndimage.distance_transform_edt(
                        ~valid_mask, return_distances=False, return_indices=True
                    )
                    grid[:] = grid[tuple(coords)]
                else:
                    raise RuntimeError("No valid points in property grid!")

    def save_lookup_table(self, filename: str = None):
        """Save lookup table to NPZ file with metadata."""
        if filename is None:
            filename = f"gas_properties_mixture_{self.mixture_name}_table.npz"
        
        filepath = os.path.join(self.config.output_dir, filename)
        
        # Prepare metadata
        metadata = {
            'fluid_name': 'Multi-Component Mixture',
            'mixture_name': self.mixture_name,
            'composition': self.composition,
            'p_min': self.config.p_min,
            'p_max': self.config.p_max, 
            'T_min': self.config.T_min,
            'T_max': self.config.T_max,
            'nP': self.config.nP,
            'nT': self.config.nT,
            'generation_time': time.strftime("%Y-%m-%d %H:%M:%S"),
            'computation_time_sec': self.computation_time,
            'failed_points': self.failed_points,
            'total_points': self.total_points
        }
        
        # Save data
        np.savez_compressed(
            filepath,
            P_grid=self.P_grid,
            T_grid=self.T_grid,
            rho_grid=self.rho_grid,
            viscosity_grid=self.viscosity_grid,
            drho_dp_grid=self.drho_dp_grid, 
            z_factor_grid=self.z_factor_grid,
            metadata=json.dumps(metadata)
        )
        
        print(f"Lookup table saved to: {filepath}")
        return filepath

    def validate_table(self) -> Dict[str, Any]:
        """Validate the generated table and return statistics."""
        validation_stats = {
            'min_density': np.nanmin(self.rho_grid),
            'max_density': np.nanmax(self.rho_grid),
            'min_viscosity': np.nanmin(self.viscosity_grid),
            'max_viscosity': np.nanmax(self.viscosity_grid),
            'min_z_factor': np.nanmin(self.z_factor_grid),
            'max_z_factor': np.nanmax(self.z_factor_grid),
            'computation_time_sec': self.computation_time,
            'failed_points': self.failed_points,
            'success_rate': (1 - self.failed_points / self.total_points) * 100
        }
        
        print("\n" + "="*50)
        print("TABLE VALIDATION RESULTS")
        print("="*50)
        print(f"Density range: {validation_stats['min_density']:.2f} - {validation_stats['max_density']:.2f} kg/m³")
        print(f"Viscosity range: {validation_stats['min_viscosity']:.2e} - {validation_stats['max_viscosity']:.2e} Pa·s")
        print(f"Z-factor range: {validation_stats['min_z_factor']:.3f} - {validation_stats['max_z_factor']:.3f}")
        print(f"Computation time: {validation_stats['computation_time_sec']:.1f} seconds")
        print(f"Success rate: {validation_stats['success_rate']:.1f}%")
        
        return validation_stats

    def create_dark_theme_layout(self, title: str, zaxis_title: str):
        """Create a consistent dark theme layout for all plots."""
        layout = dict(
            title=dict(
                text=title,
                x=0.5,
                font=dict(size=24, family="monospace", color="white")
            ),
            scene=dict(
                xaxis=dict(
                    title='Pressure (bar)',
                    titlefont=dict(size=18, family="monospace", color="white"),
                    tickfont=dict(size=14, family="monospace", color="white"),
                    gridcolor='rgb(50, 50, 50)',
                    gridwidth=2,
                    backgroundcolor='rgb(20, 20, 20)',
                    showbackground=True
                ),
                yaxis=dict(
                    title='Temperature (K)',
                    titlefont=dict(size=18, family="monospace", color="white"),
                    tickfont=dict(size=14, family="monospace", color="white"),
                    gridcolor='rgb(50, 50, 50)',
                    gridwidth=2,
                    backgroundcolor='rgb(20, 20, 20)',
                    showbackground=True
                ),
                zaxis=dict(
                    title=zaxis_title,
                    titlefont=dict(size=18, family="monospace", color="white"),
                    tickfont=dict(size=14, family="monospace", color="white"),
                    gridcolor='rgb(50, 50, 50)',
                    gridwidth=2,
                    backgroundcolor='rgb(20, 20, 20)',
                    showbackground=True
                ),
                bgcolor='rgb(10, 10, 10)',
                camera=dict(eye=dict(x=1.8, y=1.8, z=1.8))
            ),
            width=1850,
            height=970,
            font=dict(family="monospace", size=14, color="white"),
            margin=dict(l=80, r=80, b=80, t=120),
            paper_bgcolor='rgb(10, 10, 10)',
            plot_bgcolor='rgb(10, 10, 10)',
            colorway=['#00ffff', '#ff00ff', '#ffff00', '#00ff00']
        )
        
        # Add logo if available
        logo_data = self.encode_logo_to_base64()
        if logo_data:
            logo_y = 0.98 + (self.logo_scale_coef * 0.5)
            layout.update(
                images=[dict(
                    source=logo_data,
                    xref="paper", yref="paper",
                    x=0.02, y=logo_y,
                    sizex=self.logo_scale_coef,
                    sizey=self.logo_scale_coef,
                    xanchor="left", yanchor="top",
                    layer="above"
                )]
            )
        
        return layout

    def plot_property_surfaces_plotly(self, save_plots: bool = True):
        """Generate 3D surface plots of all properties using Plotly with dark theme."""
        print("Generating property visualization with Plotly (Dark Mode)...")
        
        P_mesh, T_mesh = np.meshgrid(self.P_grid/1e5, self.T_grid, indexing='ij')
        
        properties = [
            (self.rho_grid, 'Density', 'kg/m³', 'Viridis'),
            (self.viscosity_grid, 'Viscosity', 'Pa·s', 'Plasma'),
            (self.drho_dp_grid, 'drho_dP', 'kg/m³/Pa', 'Hot'),
            (self.z_factor_grid, 'Compressibility Factor', '-', 'RdYlBu')
        ]
        
        for grid, title, unit, colorscale in properties:
            fig = go.Figure(data=[
                go.Surface(
                    x=P_mesh,
                    y=T_mesh,
                    z=grid,
                    colorscale=colorscale,
                    opacity=0.95,
                    showscale=True,
                    colorbar=dict(
                        title=dict(
                            text=unit,
                            font=dict(family="monospace", size=16, color="white")
                        ),
                        titleside='right',
                        tickfont=dict(family="monospace", size=14, color="white"),
                        bgcolor='rgba(10, 10, 10, 0.8)'
                    )
                )
            ])
            
            fig.update_layout(
                **self.create_dark_theme_layout(
                    title=f'{title} - {self.mixture_name}',
                    zaxis_title=f'{title} ({unit})'
                )
            )
            
            if save_plots:
                plot_filename = f"{title.lower().replace(' ', '_')}_{self.mixture_name}.html"
                plot_filepath = os.path.join(self.config.output_dir, plot_filename)
                plot(fig, filename=plot_filepath, auto_open=False)
                print(f"3D Plot saved to: {plot_filepath}")
    
    def create_dark_contour_layout(self, title: str):
        """Create a consistent dark theme layout for contour plots."""
        layout = dict(
            title=dict(
                text=title,
                x=0.5,
                font=dict(size=24, family="monospace", color="white")
            ),
            xaxis=dict(
                title='Pressure (bar)',
                titlefont=dict(size=18, family="monospace", color="white"),
                tickfont=dict(size=14, family="monospace", color="white"),
                gridcolor='rgb(50, 50, 50)',
                gridwidth=2,
                showgrid=True,
                zerolinecolor='rgb(100, 100, 100)'
            ),
            yaxis=dict(
                title='Temperature (K)',
                titlefont=dict(size=18, family="monospace", color="white"),
                tickfont=dict(size=14, family="monospace", color="white"),
                gridcolor='rgb(50, 50, 50)',
                gridwidth=2,
                showgrid=True,
                zerolinecolor='rgb(100, 100, 100)'
            ),
            width=1850,
            height=970,
            font=dict(family="monospace", size=14, color="white"),
            margin=dict(l=80, r=80, b=80, t=120),
            paper_bgcolor='rgb(10, 10, 10)',
            plot_bgcolor='rgb(20, 20, 20)'
        )
        
        # Add logo if available
        logo_data = self.encode_logo_to_base64()
        if logo_data:
            logo_y = 0.98 + (self.logo_scale_coef * 0.3)
            layout.update(
                images=[dict(
                    source=logo_data,
                    xref="paper", yref="paper",
                    x=0.02, y=logo_y,
                    sizex=self.logo_scale_coef,
                    sizey=self.logo_scale_coef,
                    xanchor="left", yanchor="top",
                    layer="above"
                )]
            )
        
        return layout
    
    def plot_property_contours_plotly(self, save_plots: bool = True):
        """Generate 2D contour plots of all properties using Plotly with dark theme."""
        print("Generating contour plots with Plotly (Dark Mode)...")
        
        # Define properties and their settings
        properties = [
            (self.rho_grid, 'Density', 'kg/m³', 'Viridis'),
            (self.viscosity_grid, 'Viscosity', 'Pa·s', 'Plasma'),
            (self.drho_dp_grid, 'drho_dP', 'kg/m³/Pa', 'Hot'),
            (self.z_factor_grid, 'Compressibility Factor', '-', 'RdYlBu')
        ]
        
        # Create separate figures for each property
        for grid, title, unit, colorscale in properties:
            fig = go.Figure(data=[
                go.Contour(
                    x=self.P_grid/1e5,
                    y=self.T_grid,
                    z=grid,
                    colorscale=colorscale,
                    connectgaps=True,
                    colorbar=dict(
                        title=dict(
                            text=unit,
                            font=dict(family="monospace", size=16, color="white")
                        ),
                        titleside='right',
                        tickfont=dict(family="monospace", size=14, color="white"),
                        bgcolor='rgba(10, 10, 10, 0.8)'
                    ),
                    contours=dict(
                        coloring='heatmap',
                        showlabels=True,
                        labelfont=dict(family="monospace", size=12, color="white")
                    )
                )
            ])
            
            # Apply dark theme layout
            fig.update_layout(
                **self.create_dark_contour_layout(
                    title=f'{title} Contour - {self.mixture_name}'
                )
            )
            
            if save_plots:
                plot_filename = f"{title.lower().replace(' ', '_')}_contour_{self.mixture_name}.html"
                plot_filepath = os.path.join(self.config.output_dir, plot_filename)
                plot(fig, filename=plot_filepath, auto_open=False)
                print(f"Contour plot saved to: {plot_filepath}")


# Example usage for standalone execution
if __name__ == "__main__":
    composition = {
        "Nitrogen": 0.021844,
        "CarbonDioxide": 0.000156,
        "Methane": 0.963636,
        "Ethane": 0.012160,
        "Propane": 0.001440,
        "IsoButane": 0.000175,
        "n-Butane": 0.000163,
        "Isopentane": 0.000066,
        "n-Pentane": 0.000020,
        "n-Hexane": 0.000035,
    }

    config = LookupTableConfig(
        composition=composition,
        p_min=40e5,  # 40 bar
        p_max=80e5,  # 80 bar
        T_min=280.0,
        T_max=330.0,
        nP=50,
        nT=50,
        output_dir="./lookup_tables"
    )

    generator = MultiComponentGasPropertyTableGenerator(config)
    generator.fill_property_grids()
    generator.handle_invalid_points()
    generator.validate_table()
    generator.save_lookup_table()
    generator.plot_property_surfaces_plotly(save_plots=True)
    generator.plot_property_contours_plotly(save_plots=True)
