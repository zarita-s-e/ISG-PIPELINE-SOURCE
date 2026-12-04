"""

Standalone script to pre-compute thermophysical property grids (density, viscosity, 
Z-factor) for complex natural gas mixtures using multi-processing.

Context:
Real natural gas is not pure methane. It contains heavier hydrocarbons (ethane, 
propane, butanes), inerts (nitrogen, CO2), and trace elements. The thermodynamic 
behavior of these mixtures diverges significantly from pure methane, especially 
near the phase envelope (dew point).

This module utilizes the rigorous CoolProp HEOS (Helmholtz Energy Equation of 
State) abstract state backend. Because evaluating the HEOS for a 10-component 
mixture requires complex iterative mixing rules, it is orders of magnitude slower 
than pure fluids. To make transient simulations viable, we distribute the 
calculations across multiple CPU cores to generate the offline grid.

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
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Dict, Any, Optional
from multiprocessing import Pool, cpu_count
from functools import partial

DEFAULT_GRID_RESOLUTION = 50
SUPPORTED_GRID_RESOLUTIONS = (50, 100, 200)

def build_heos_mix_string(comp_dict):
    """
    Builds the HEOS mixture identifier string required by CoolProp.

    Mathematical Context:
    The user-provided mole fractions might not sum exactly to 1.0 due to 
    truncation or lab chromatography reporting conventions. We must strictly 
    normalize them before passing them to the Helmholtz mixing rules.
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
    Extracts thermophysical properties for a mixture state.

    Context:
    Instead of approximating derivatives using finite differences 
    (e.g., [ρ(P+ΔP) - ρ(P)] / ΔP), we utilize the exact analytical derivatives 
    provided by the Helmholtz Energy topology via `first_partial_deriv`. This 
    guarantees mathematical consistency for the ODE solver's Jacobian.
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

    # Compressibility factor (Z = P / (ρ R_spec T))
    # We use Methane's universal gas constant access method as a proxy for R_u
    R = CP.PropsSI('GAS_CONSTANT', 'Methane')  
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
    Multiprocessing worker payload computing a single isobaric sweep (constant P).

    By fixing Pressure and sweeping Temperature, we can reuse the identical 
    `AbstractState` object in memory, avoiding the massive overhead of re-parsing 
    the mixture string and instantiating mixing rules for every single point.
    """
    if len(args) == 5:
        i, P, T_grid, comp_dict, fast_gas_phase = args
    else:
        i, P, T_grid, comp_dict = args
        fast_gas_phase = True
    
    nT = len(T_grid)
    rho_row = np.full(nT, np.nan)
    visc_row = np.full(nT, np.nan)
    drhodp_row = np.full(nT, np.nan)
    z_row = np.full(nT, np.nan)
    failed = 0
    
    try:
        # Create state ONCE for this pressure slice
        mix_string, mole_fracs = build_heos_mix_string(comp_dict)
        state = AbstractState("HEOS", mix_string)
        state.set_mole_fractions(mole_fracs)
        if fast_gas_phase:
            state.specify_phase(CP.iphase_gas)
        
        R = CP.PropsSI('GAS_CONSTANT', 'Methane')
        M = state.molar_mass()
        R_specific = R / M
        
        # Sweep all temperatures
        for j, T in enumerate(T_grid):
            try:
                try:
                    state.update(CP.PT_INPUTS, P, T)
                except Exception:
                    if fast_gas_phase:
                        state.unspecify_phase()
                        try:
                            state.update(CP.PT_INPUTS, P, T)
                        finally:
                            state.specify_phase(CP.iphase_gas)
                    else:
                        raise
                
                rho_val = state.rhomass()
                visc_val = state.viscosity()
                drhodp_val = state.first_partial_deriv(CP.iDmass, CP.iP, CP.iT)
                z_val = P / (rho_val * R_specific * T)

                rho_row[j] = rho_val
                visc_row[j] = visc_val
                drhodp_row[j] = drhodp_val
                z_row[j] = z_val

                if not (
                    np.isfinite(rho_val)
                    and np.isfinite(visc_val)
                    and np.isfinite(drhodp_val)
                    and np.isfinite(z_val)
                ):
                    failed += 1
                
            except Exception:
                failed += 1
                # Point remains NaN, handled later by imputation
                
    except Exception:
        # State creation failed entirely
        failed = nT
    
    return (i, rho_row, visc_row, drhodp_row, z_row, failed)


@dataclass
class LookupTableConfig:
    """
    Configuration parameters for mixture lookup table generation.
    Supports configurable grid resolutions (50x50 default up to 200x200+).
    """
    composition: Dict[str, float]  # CoolProp name : mole fraction
    p_min: float          
    p_max: float          
    T_min: float          
    T_max: float          
    nP: int = DEFAULT_GRID_RESOLUTION
    nT: int = DEFAULT_GRID_RESOLUTION
    output_dir: str = "./lookup_tables"

    def __post_init__(self):
        self.nP = int(self.nP)
        self.nT = int(self.nT)
        if self.nP < 2 or self.nT < 2:
            raise ValueError(f"Grid resolution must satisfy nP >= 2 and nT >= 2 (got {self.nP}x{self.nT}).")
        if self.p_max <= self.p_min:
            raise ValueError(f"p_max ({self.p_max}) must be greater than p_min ({self.p_min}).")
        if self.T_max <= self.T_min:
            raise ValueError(f"T_max ({self.T_max}) must be greater than T_min ({self.T_min}).")


class MultiComponentGasPropertyTableGenerator:
    """
    Orchestrates the parallel evaluation of a multi-component fluid mesh.
    """
    
    def __init__(self, config: LookupTableConfig):
        self.config = config
        self.composition = config.composition
        
        self.mixture_name = self._create_mixture_name()
        os.makedirs(config.output_dir, exist_ok=True)
        
        self.P_grid = np.linspace(config.p_min, config.p_max, config.nP)
        self.T_grid = np.linspace(config.T_min, config.T_max, config.nT)
        
        self.rho_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        self.viscosity_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        self.drho_dp_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        self.z_factor_grid = np.full((config.nP, config.nT), np.nan, dtype=float)
        
        self.computation_time = 0.0
        self.failed_points = 0
        self.total_points = config.nP * config.nT
        self.repaired_points_by_grid: Dict[str, int] = {
            "rho_grid": 0,
            "drho_dp_grid": 0,
            "viscosity_grid": 0,
            "z_factor_grid": 0,
        }

        repo_root = Path(__file__).resolve().parent.parent
        self.logo_path = str(repo_root / "assets" / "In-Salah-Gas-Bordered.png")
        self.logo_scale_coef = 0.3

    def _create_mixture_name(self) -> str:
        """Derives a safe filename based on the top 3 dominant chemical species."""
        sorted_comps = sorted(self.composition.items(), key=lambda x: x[1], reverse=True)
        top_comps = sorted_comps[:3]
        name_parts = [f"{comp}_{frac:.1%}" for comp, frac in top_comps]
        return "_".join(name_parts).replace("%", "pct")

    def encode_logo_to_base64(self):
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

    def fill_property_grids(
        self,
        use_parallel: bool = True,
        n_processes: Optional[int] = None,
        auto_repair: bool = True,
        fast_gas_phase: bool = True,
    ):
        """
        Dispatches isobaric slices to a multiprocessing pool to parallelize 
        the dense matrix generation.
        """
        print(f"Computing properties for {self.total_points} points...")
        print(f"Pressure range: {self.config.p_min/1e5:.1f} - {self.config.p_max/1e5:.1f} bar")
        print(f"Temperature range: {self.config.T_min:.1f} - {self.config.T_max:.1f} K")
        print(f"Mixture composition:")
        for comp, frac in sorted(self.composition.items(), key=lambda x: x[1], reverse=True):
            if frac > 0:
                print(f"  {comp}: {frac:.4%}")
        
        start_time = time.time()
        self.failed_points = 0
        
        if use_parallel:
            if n_processes is None:
                # Leave one core free to keep OS responsive
                n_processes = max(1, cpu_count() - 1)  
            
            print(f"\nUsing parallel processing with {n_processes} workers...")
            
            args_list = [
                (i, P, self.T_grid, self.composition, fast_gas_phase)
                for i, P in enumerate(self.P_grid)
            ]
            
            with Pool(processes=n_processes) as pool:
                results = []
                for i, result in enumerate(pool.imap(_compute_pressure_slice, args_list)):
                    results.append(result)
                    if (i + 1) % max(1, len(args_list) // 10) == 0:
                        print(f"Progress: {i+1}/{len(args_list)} isobars "
                              f"({(i+1)/len(args_list)*100:.1f}%)")
            
            # Reconstruct the 2D arrays from the scattered 1D results
            for i, rho_row, visc_row, drhodp_row, z_row, failed in results:
                self.rho_grid[i, :] = rho_row
                self.viscosity_grid[i, :] = visc_row
                self.drho_dp_grid[i, :] = drhodp_row
                self.z_factor_grid[i, :] = z_row
                self.failed_points += failed
                
        else:
            print("\nUsing sequential processing...")
            for i, P in enumerate(self.P_grid):
                if (i + 1) % max(1, self.config.nP // 10) == 0:
                    print(f"Progress: {i+1}/{self.config.nP} pressure points "
                          f"({(i+1)/self.config.nP*100:.1f}%)")
                
                _, rho_row, visc_row, drhodp_row, z_row, failed = \
                    _compute_pressure_slice((i, P, self.T_grid, self.composition, fast_gas_phase))
                
                self.rho_grid[i, :] = rho_row
                self.viscosity_grid[i, :] = visc_row
                self.drho_dp_grid[i, :] = drhodp_row
                self.z_factor_grid[i, :] = z_row
                self.failed_points += failed

        self.computation_time = time.time() - start_time
        print(f"\nComputation completed in {self.computation_time:.1f} seconds")
        print(f"Average: {self.computation_time/self.total_points*1000:.2f} ms per point")

        if auto_repair:
            self.handle_invalid_points()

    def handle_invalid_points(self) -> Dict[str, int]:
        """
        Unconditionally repairs non-finite (NaN or Inf) numerical voids across
        every 2D surface (rho_grid, drho_dp_grid, viscosity_grid, z_factor_grid)
        via nearest-neighbor Euclidean distance transform interpolation,
        independent of ``self.failed_points``.
        """
        from scipy import ndimage
        
        grids_to_fix = [
            ("rho_grid", self.rho_grid),
            ("drho_dp_grid", self.drho_dp_grid),
            ("viscosity_grid", self.viscosity_grid),
            ("z_factor_grid", self.z_factor_grid),
        ]
        
        repaired_counts: Dict[str, int] = {}
        total_repaired = 0
        for grid_name, grid in grids_to_fix:
            valid_mask = np.isfinite(grid)
            n_invalid = int(np.sum(~valid_mask))
            repaired_counts[grid_name] = n_invalid
            if n_invalid > 0:
                if np.any(valid_mask):
                    coords = ndimage.distance_transform_edt(
                        ~valid_mask, return_distances=False, return_indices=True
                    )
                    grid[:] = grid[tuple(coords)]
                    total_repaired += n_invalid
                else:
                    raise RuntimeError(f"No valid points in property grid '{grid_name}'!")
        
        if total_repaired > 0:
            for k, v in repaired_counts.items():
                self.repaired_points_by_grid[k] = self.repaired_points_by_grid.get(k, 0) + v
            print(f"Repaired {total_repaired} non-finite grid cells across surfaces: {repaired_counts}")
        else:
            print("All 4 property grids verified finite (0 NaN/Inf cells).")
        
        return repaired_counts

    def save_lookup_table(self, filename: str = None):
        """Serializes the multi-component grids into a compressed Numpy archive."""
        # Defensive unconditional NaN/Inf repair guarantee prior to serialization
        if any(
            not np.all(np.isfinite(g))
            for g in (self.rho_grid, self.drho_dp_grid, self.viscosity_grid, self.z_factor_grid)
        ):
            self.handle_invalid_points()

        if filename is None:
            filename = f"gas_properties_mixture_{self.mixture_name}_table.npz"
        
        filepath = os.path.join(self.config.output_dir, filename)
        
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
            'repaired_points_by_grid': dict(self.repaired_points_by_grid),
            'total_points': self.total_points
        }
        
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
        """Provides statistical summaries of the generated mesh."""
        nonfinite_counts = {
            'rho_grid': int(np.sum(~np.isfinite(self.rho_grid))),
            'drho_dp_grid': int(np.sum(~np.isfinite(self.drho_dp_grid))),
            'viscosity_grid': int(np.sum(~np.isfinite(self.viscosity_grid))),
            'z_factor_grid': int(np.sum(~np.isfinite(self.z_factor_grid))),
        }
        validation_stats = {
            'min_density': np.nanmin(self.rho_grid),
            'max_density': np.nanmax(self.rho_grid),
            'min_viscosity': np.nanmin(self.viscosity_grid),
            'max_viscosity': np.nanmax(self.viscosity_grid),
            'min_z_factor': np.nanmin(self.z_factor_grid),
            'max_z_factor': np.nanmax(self.z_factor_grid),
            'computation_time_sec': self.computation_time,
            'failed_points': self.failed_points,
            'nonfinite_counts': nonfinite_counts,
            'total_nonfinite': int(sum(nonfinite_counts.values())),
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
        """Constructs a high-contrast dark layout for Plotly 3D renders."""
        layout = dict(
            title=dict(
                text=title,
                x=0.5,
                font=dict(size=24, family="monospace", color="white")
            ),
            scene=dict(
                xaxis=dict(
                    title=dict(
                        text='Pressure (bar)',
                        font=dict(size=18, family="monospace", color="white"),
                    ),
                    tickfont=dict(size=14, family="monospace", color="white"),
                    gridcolor='rgb(50, 50, 50)',
                    gridwidth=2,
                    backgroundcolor='rgb(20, 20, 20)',
                    showbackground=True
                ),
                yaxis=dict(
                    title=dict(
                        text='Temperature (K)',
                        font=dict(size=18, family="monospace", color="white"),
                    ),
                    tickfont=dict(size=14, family="monospace", color="white"),
                    gridcolor='rgb(50, 50, 50)',
                    gridwidth=2,
                    backgroundcolor='rgb(20, 20, 20)',
                    showbackground=True
                ),
                zaxis=dict(
                    title=dict(
                        text=zaxis_title,
                        font=dict(size=18, family="monospace", color="white"),
                    ),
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
        """Generates 3D surface charts of the mixture properties."""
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
                            side='right',
                            font=dict(family="monospace", size=16, color="white")
                        ),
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
        """Constructs layout parameters for 2D contour maps."""
        layout = dict(
            title=dict(
                text=title,
                x=0.5,
                font=dict(size=24, family="monospace", color="white")
            ),
            xaxis=dict(
                title=dict(
                    text='Pressure (bar)',
                    font=dict(size=18, family="monospace", color="white"),
                ),
                tickfont=dict(size=14, family="monospace", color="white"),
                gridcolor='rgb(50, 50, 50)',
                gridwidth=2,
                showgrid=True,
                zerolinecolor='rgb(100, 100, 100)'
            ),
            yaxis=dict(
                title=dict(
                    text='Temperature (K)',
                    font=dict(size=18, family="monospace", color="white"),
                ),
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
        """Generates 2D top-down contours for the mixture."""
        print("Generating contour plots with Plotly (Dark Mode)...")
        
        properties = [
            (self.rho_grid, 'Density', 'kg/m³', 'Viridis'),
            (self.viscosity_grid, 'Viscosity', 'Pa·s', 'Plasma'),
            (self.drho_dp_grid, 'drho_dP', 'kg/m³/Pa', 'Hot'),
            (self.z_factor_grid, 'Compressibility Factor', '-', 'RdYlBu')
        ]
        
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
                            side='right',
                            font=dict(family="monospace", size=16, color="white")
                        ),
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


def repair_pvt_npz(npz_path: str, output_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Unconditionally repairs non-finite (NaN or Inf) entries on all four 2D grids
    (`rho_grid`, `drho_dp_grid`, `viscosity_grid`, `z_factor_grid`) of an existing
    PVT `.npz` archive using nearest-neighbor Euclidean distance transform
    imputation, and saves the repaired archive.

    Parameters
    ----------
    npz_path : str
        Path to the source `.npz` lookup table.
    output_path : str, optional
        Destination path for the repaired `.npz` archive. Defaults to overwriting
        ``npz_path`` in place.

    Returns
    -------
    dict
        Summary dictionary containing ``output_path``, ``repaired_points_by_grid``,
        ``remaining_nonfinite_by_grid``, and ``grid_shape``.
    """
    from scipy import ndimage

    src = Path(npz_path)
    dst = Path(output_path) if output_path is not None else src

    with np.load(src, allow_pickle=True) as data:
        P_grid = np.array(data["P_grid"], dtype=np.float64)
        T_grid = np.array(data["T_grid"], dtype=np.float64)
        grids = {
            "rho_grid": np.array(data["rho_grid"], dtype=np.float64),
            "drho_dp_grid": np.array(data["drho_dp_grid"], dtype=np.float64),
            "viscosity_grid": np.array(data["viscosity_grid"], dtype=np.float64),
            "z_factor_grid": np.array(data["z_factor_grid"], dtype=np.float64),
        }
        metadata = json.loads(str(data["metadata"]))

    repaired_counts: Dict[str, int] = {}
    for grid_name, grid in grids.items():
        valid_mask = np.isfinite(grid)
        n_invalid = int(np.sum(~valid_mask))
        repaired_counts[grid_name] = n_invalid
        if n_invalid > 0:
            if not np.any(valid_mask):
                raise RuntimeError(f"No valid points in property grid '{grid_name}'!")
            coords = ndimage.distance_transform_edt(
                ~valid_mask, return_distances=False, return_indices=True
            )
            grid[:] = grid[tuple(coords)]

    remaining = {k: int(np.sum(~np.isfinite(v))) for k, v in grids.items()}
    metadata["repaired_points_by_grid"] = repaired_counts
    metadata["repair_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    metadata["failed_points"] = int(max(metadata.get("failed_points", 0), max(repaired_counts.values())))

    np.savez_compressed(
        dst,
        P_grid=P_grid,
        T_grid=T_grid,
        rho_grid=grids["rho_grid"],
        viscosity_grid=grids["viscosity_grid"],
        drho_dp_grid=grids["drho_dp_grid"],
        z_factor_grid=grids["z_factor_grid"],
        metadata=json.dumps(metadata),
    )

    return {
        "output_path": str(dst),
        "grid_shape": tuple(grids["rho_grid"].shape),
        "repaired_points_by_grid": repaired_counts,
        "remaining_nonfinite_by_grid": remaining,
    }


# Example usage for standalone execution
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate multi-component CoolProp HEOS PVT lookup table.")
    parser.add_argument("--p-min-bar", type=float, default=1.0, help="Minimum pressure [bar abs] (default: 1.0)")
    parser.add_argument("--p-max-bar", type=float, default=100.0, help="Maximum pressure [bar abs] (default: 100.0)")
    parser.add_argument("--T-min", type=float, default=230.0, help="Minimum temperature [K] (default: 230.0)")
    parser.add_argument("--T-max", type=float, default=350.0, help="Maximum temperature [K] (default: 350.0)")
    parser.add_argument("--nP", type=int, default=DEFAULT_GRID_RESOLUTION, help="Pressure grid points (default: 50)")
    parser.add_argument("--nT", type=int, default=DEFAULT_GRID_RESOLUTION, help="Temperature grid points (default: 50)")
    parser.add_argument("--output-dir", type=str, default="./lookup_tables", help="Output directory")
    parser.add_argument("--no-plots", action="store_true", help="Skip HTML surface/contour plot generation")
    args = parser.parse_args()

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
        p_min=args.p_min_bar * 1e5,
        p_max=args.p_max_bar * 1e5,
        T_min=args.T_min,
        T_max=args.T_max,
        nP=args.nP,
        nT=args.nT,
        output_dir=args.output_dir,
    )

    generator = MultiComponentGasPropertyTableGenerator(config)
    generator.fill_property_grids()
    generator.handle_invalid_points()
    generator.validate_table()
    generator.save_lookup_table()
    if not args.no_plots:
        generator.plot_property_surfaces_plotly(save_plots=True)
        generator.plot_property_contours_plotly(save_plots=True)
