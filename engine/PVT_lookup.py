"""

Standalone script to pre-compute gas properties (density, viscosity, Z-factor) 
over operational pressure and temperature ranges.

Context:
Evaluating the Helmholtz Energy Equation of State (HEOS) is a computationally 
expensive iterative process. Doing this inline during a transient integration 
with millions of node evaluations is prohibitively slow. 

Instead, we pre-solve the HEOS equations over a dense 2D grid of Pressure (P) 
and Temperature (T) prior to simulation. The simulation engine then uses 
highly optimized bilinear interpolation (`RegularGridInterpolator`) to retrieve 
properties instantaneously. 

We compute:
    1. Density (ρ)
    2. Dynamic Viscosity (μ)
    3. Isothermal Density Derivative (∂ρ/∂P)_T (required for mass conservation formulation)
    4. Compressibility Factor (Z)

AUTHOR: ISG HRM TECH-PUITS ZARITA Salah Eddine
DATE: November 2025
==================================================================================
"""

import numpy as np
import plotly.graph_objects as go
import plotly.subplots as sp
from plotly.offline import plot
import base64
import CoolProp.CoolProp as CP
from scipy.interpolate import RegularGridInterpolator
import json
import time
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Dict, Any

DEFAULT_GRID_RESOLUTION = 50
SUPPORTED_GRID_RESOLUTIONS = (50, 100, 200)

@dataclass
class LookupTableConfig:
    """
    Configuration dataclass for pure-fluid lookup table generation.

    Attributes
    ----------
    fluid_name : str
        CoolProp canonical name (e.g., 'Methane').
    p_min : float
        Minimum pressure boundary of the grid [Pa].
    p_max : float
        Maximum pressure boundary of the grid [Pa].  
    T_min : float
        Minimum temperature boundary of the grid [K].
    T_max : float
        Maximum temperature boundary of the grid [K].
    nP : int, optional
        Number of discretization points along the pressure axis (default 50; supports up to 200+).
    nT : int, optional
        Number of discretization points along the temperature axis (default 50; supports up to 200+).
    output_dir : str, optional
        Directory to save the resulting `.npz` file and HTML visualizations.
    """
    fluid_name: str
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

class GasPropertyTableGenerator:
    """
    Core engine for querying CoolProp and structuring the 2D property grids.

    The generator systematically walks the (P, T) domain, extracting thermodynamic 
    states. It handles failure conditions (e.g., falling into a two-phase region) 
    using nearest-neighbor imputation, ensuring the solver never encounters a NaN.
    """
    
    def __init__(self, config: LookupTableConfig):
        self.config = config
        self.fluid_name = config.fluid_name
        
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
        self.repaired_points_by_grid: Dict[str, int] = {
            "rho_grid": 0,
            "drho_dp_grid": 0,
            "viscosity_grid": 0,
            "z_factor_grid": 0,
        }

        # Logo configuration (resolved relative to repository root)
        repo_root = Path(__file__).resolve().parent.parent
        self.logo_path = str(repo_root / "assets" / "In-Salah-Gas-Bordered.png")
        self.logo_scale_coef = 0.3

    def encode_logo_to_base64(self):
        """Encodes logo image to base64 for embedding in Plotly offline charts."""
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
        Interrogates the CoolProp library for a specific thermodynamic state.
        
        Mathematical Context:
        Isothermal compressibility (kappa_T) is defined as:
            kappa_T = (1/ρ) * (∂ρ/∂P)_T
        Therefore, we extract the required derivative directly via:
            (∂ρ/∂P)_T = ρ * kappa_T
            
        Compressibility Factor Z:
            Z = P / (ρ * R_specific * T)

        Parameters
        ----------
        P : float
            Absolute pressure [Pa].
        T : float
            Absolute temperature [K].

        Returns
        -------
        Tuple[float, float, float, float]
            Density [kg/m³], Viscosity [Pa·s], ∂ρ/∂P [kg/m³/Pa], Z-factor [-].
            Returns (NaN, NaN, NaN, NaN) if the solver fails.
        """
        try:
            # Density
            rho = CP.PropsSI('D', 'P', P, 'T', T, self.fluid_name)
            
            # Viscosity
            viscosity = CP.PropsSI('V', 'P', P, 'T', T, self.fluid_name)
            
            # Isothermal compressibility and derivative
            kappa_T = CP.PropsSI('isothermal_compressibility', 'P', P, 'T', T, self.fluid_name)
            drho_dp = rho * kappa_T
            
            # Compressibility factor Z = P / (ρ R T)
            R_specific = CP.PropsSI('GAS_CONSTANT', self.fluid_name) / CP.PropsSI('M', self.fluid_name)
            z_factor = P / (rho * R_specific * T)
            
            return rho, viscosity, drho_dp, z_factor
            
        except Exception as e:
            # Return NaN for failed computations (e.g., inside phase envelope)
            print(f"  Warning: Failed at P={P/1e5:.1f} bar, T={T:.1f} K: {str(e)}")
            return np.nan, np.nan, np.nan, np.nan

    def fill_property_grids(self, auto_repair: bool = True):
        """Iterates sequentially through the 2D grid to compute properties."""
        print(f"Computing properties for {self.total_points} points...")
        print(f"Pressure range: {self.config.p_min/1e5:.1f} - {self.config.p_max/1e5:.1f} bar")
        print(f"Temperature range: {self.config.T_min:.1f} - {self.config.T_max:.1f} K")
        
        start_time = time.time()
        self.failed_points = 0
        
        for i, P in enumerate(self.P_grid):
            print(f"Progress: {i+1}/{self.config.nP} pressure points "
                  f"({(i+1)/self.config.nP*100:.1f}%)")
                  
            for j, T in enumerate(self.T_grid):
                rho, viscosity, drho_dp, z_factor = self.compute_properties_at_point(P, T)
                
                self.rho_grid[i, j] = rho
                self.viscosity_grid[i, j] = viscosity
                self.drho_dp_grid[i, j] = drho_dp
                self.z_factor_grid[i, j] = z_factor
                
                if not (
                    np.isfinite(rho)
                    and np.isfinite(viscosity)
                    and np.isfinite(drho_dp)
                    and np.isfinite(z_factor)
                ):
                    self.failed_points += 1

        self.computation_time = time.time() - start_time
        if auto_repair:
            self.handle_invalid_points()

    def handle_invalid_points(self) -> Dict[str, int]:
        """
        Unconditionally scans and repairs any non-finite (NaN or Inf) holes on
        every 2D property surface (rho_grid, drho_dp_grid, viscosity_grid,
        z_factor_grid) using nearest-neighbor Euclidean distance transform
        imputation, independent of ``self.failed_points``.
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

    def create_interpolators(self) -> Dict[str, RegularGridInterpolator]:
        """Creates mathematical interpolation surfaces for the generated grids."""
        print("Creating interpolators...")
        
        interpolators = {}
        
        property_grids = {
            'density': self.rho_grid,
            'viscosity': self.viscosity_grid, 
            'drho_dp': self.drho_dp_grid,
            'z_factor': self.z_factor_grid
        }
        
        for prop_name, grid in property_grids.items():
            interpolators[prop_name] = RegularGridInterpolator(
                (self.P_grid, self.T_grid),
                grid,
                method='linear',
                bounds_error=False,
                fill_value=None  # Allow limited extrapolation
            )
            
        return interpolators

    def save_lookup_table(self, filename: str = None):
        """
        Persists the multi-dimensional arrays and configuration metadata into 
        a compressed NPZ archive for consumption by the transient engine.
        """
        # Defensive unconditional NaN/Inf repair guarantee prior to serialization
        if any(
            not np.all(np.isfinite(g))
            for g in (self.rho_grid, self.drho_dp_grid, self.viscosity_grid, self.z_factor_grid)
        ):
            self.handle_invalid_points()

        if filename is None:
            filename = f"gas_properties_{self.fluid_name.lower()}_table.npz"
        
        filepath = os.path.join(self.config.output_dir, filename)
        
        # Prepare metadata
        metadata = {
            'fluid_name': self.fluid_name,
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
        
        # Save data
        np.savez_compressed(
            filepath,
            P_grid=self.P_grid,
            T_grid=self.T_grid,
            rho_grid=self.rho_grid,
            viscosity_grid=self.viscosity_grid,
            drho_dp_grid=self.drho_dp_grid, 
            z_factor_grid=self.z_factor_grid,
            metadata=json.dumps(metadata)  # Save metadata as JSON string
        )
        
        print(f"Lookup table saved to: {filepath}")
        return filepath

    def validate_table(self) -> Dict[str, Any]:
        """Provides statistical sanity checks on the generated thermodynamic bounds."""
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

    def sanitize_filename(self, name: str) -> str:
        """Sanitizes plot titles into safe filesystem paths."""
        replacements = {
            '/': '_per_',
            '\\': '_',
            ':': '_',
            '*': '_',
            '?': '_',
            '"': '_',
            '<': '_',
            '>': '_',
            '|': '_',
            'ρ': 'rho',  
            '∂': 'd',    
        }
        
        sanitized = name
        for old, new in replacements.items():
            sanitized = sanitized.replace(old, new)
        
        return sanitized

    def create_dark_theme_layout(self, title: str, zaxis_title: str):
        """Constructs a high-contrast Cyberpunk-esque Plotly layout."""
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

    def plot_property_surfaces_plotly(self, save_plots: bool = True):
        """Renders 3D thermodynamic manifolds for visual validation."""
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
                    ),
                    lighting=dict(
                        ambient=0.4,
                        diffuse=0.8,
                        fresnel=0.1,
                        specular=0.5,
                        roughness=0.5
                    ),
                    lightposition=dict(x=100, y=100, z=1000)
                )
            ])
            
            fig.update_layout(
                **self.create_dark_theme_layout(
                    title=f'{title} - {self.fluid_name}',
                    zaxis_title=f'{title} ({unit})'
                )
            )
            
            if save_plots:
                safe_title = self.sanitize_filename(title.lower().replace(' ', '_'))
                plot_filename = f"{safe_title}_{self.fluid_name.lower()}.html"
                plot_filepath = os.path.join(self.config.output_dir, plot_filename)
                
                try:
                    plot(fig, 
                         filename=plot_filepath, 
                         auto_open=False,
                         config=dict(
                             displayModeBar=True,
                             displaylogo=False,
                             toImageButtonOptions=dict(
                                 format='png',
                                 filename=plot_filename.replace('.html', ''),
                                 height=1200,
                                 width=1600,
                                 scale=2
                             )
                         ),
                         include_plotlyjs=True)
                    print(f"3D Plot saved to: {plot_filepath}")
                except Exception as e:
                    print(f"Error saving plot {plot_filename}: {e}")
                    simple_filename = f"property_{len(plot_filename)}_{self.fluid_name.lower()}.html"
                    simple_filepath = os.path.join(self.config.output_dir, simple_filename)
                    plot(fig, filename=simple_filepath, auto_open=False)
                    print(f"Plot saved with fallback name: {simple_filepath}")
            
            if not save_plots:
                fig.show()

    def plot_property_contours_plotly(self, save_plots: bool = True):
        """Renders 2D top-down contour maps of the properties."""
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
                    title=f'{title} Contour - {self.fluid_name}'
                )
            )
            
            if save_plots:
                safe_title = self.sanitize_filename(title.lower().replace(' ', '_'))
                plot_filename = f"{safe_title}_contour_{self.fluid_name.lower()}.html"
                plot_filepath = os.path.join(self.config.output_dir, plot_filename)
                
                try:
                    plot(fig, 
                         filename=plot_filepath, 
                         auto_open=False,
                         config=dict(
                             displayModeBar=True,
                             displaylogo=False,
                             toImageButtonOptions=dict(
                                 format='png',
                                 filename=plot_filename.replace('.html', ''),
                                 height=1000,
                                 width=1400,
                                 scale=2
                             )
                         ),
                         include_plotlyjs=True)
                    print(f"Contour plot saved to: {plot_filepath}")
                except Exception as e:
                    print(f"Error saving contour plot {plot_filename}: {e}")
                    simple_filename = f"contour_{len(plot_filename)}_{self.fluid_name.lower()}.html"
                    simple_filepath = os.path.join(self.config.output_dir, simple_filename)
                    plot(fig, filename=simple_filepath, auto_open=False)
                    print(f"Contour plot saved with fallback name: {simple_filepath}")
            
            if not save_plots:
                fig.show()

def main():
    """Main execution function - Adjust grid density and bounds here."""
    
    # =========================================================================
    # CONFIGURATION PARAMETERS - SET THESE VALUES
    # =========================================================================
    FLUID_NAME = "Methane"
    P_MIN_BAR = 40.0      # Minimum pressure [bar]
    P_MAX_BAR = 80.0      # Maximum pressure [bar]
    T_MIN = 280.0         # Minimum temperature [K]
    T_MAX = 330.0         # Maximum temperature [K]
    N_PRESSURE_POINTS = 100
    N_TEMPERATURE_POINTS = 100
    OUTPUT_DIR = "./lookup_tables"
    GENERATE_PLOTS = True
    GENERATE_CONTOURS = True
    # =========================================================================
    
    # Convert pressure from bar to Pa
    p_min = P_MIN_BAR * 1e5
    p_max = P_MAX_BAR * 1e5
    
    config = LookupTableConfig(
        fluid_name=FLUID_NAME,
        p_min=p_min,
        p_max=p_max,
        T_min=T_MIN,
        T_max=T_MAX,
        nP=N_PRESSURE_POINTS,
        nT=N_TEMPERATURE_POINTS,
        output_dir=OUTPUT_DIR
    )
    
    print("="*60)
    print("GAS PROPERTY LOOKUP TABLE GENERATOR")
    print("="*60)
    print("CONFIGURATION:")
    print(f"  Fluid: {config.fluid_name}")
    print(f"  Pressure range: {config.p_min/1e5:.1f} - {config.p_max/1e5:.1f} bar")
    print(f"  Temperature range: {config.T_min:.1f} - {config.T_max:.1f} K")
    print(f"  Grid size: {config.nP} × {config.nT} = {config.nP * config.nT} points")
    print(f"  Output directory: {config.output_dir}")
    print(f"  Generate 3D plots: {'Yes' if GENERATE_PLOTS else 'No'}")
    print(f"  Generate contour plots: {'Yes' if GENERATE_CONTOURS else 'No'}")
    print("="*60)
    
    generator = GasPropertyTableGenerator(config)
    
    try:
        generator.fill_property_grids()
        generator.handle_invalid_points()
        validation_stats = generator.validate_table()
        output_file = generator.save_lookup_table()
        
        if GENERATE_PLOTS:
            generator.plot_property_surfaces_plotly(save_plots=True)
        if GENERATE_CONTOURS:
            generator.plot_property_contours_plotly(save_plots=True)
        
        print(f"\n✅ Lookup table generation completed successfully!")
        print(f"📁 Output file: {output_file}")
        
        # Spot check validation
        print("\n" + "="*50)
        print("TEST INTERPOLATION AT MIDPOINT")
        print("="*50)
        test_P = (p_min + p_max) / 2
        test_T = (T_MIN + T_MAX) / 2
        
        interpolators = generator.create_interpolators()
        test_point = np.array([test_P, test_T])
        
        print(f"Test interpolation at P={test_P/1e5:.1f} bar, T={test_T:.1f} K:")
        for prop_name, interp in interpolators.items():
            value = float(interp(test_point).item())
            print(f"  {prop_name:12s}: {value:.6g}")
        
    except Exception as e:
        print(f"\n❌ Lookup table generation failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()