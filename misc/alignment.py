import pandas as pd
import numpy as np
import plotly.graph_objects as go
from PIL import Image
from pathlib import Path   

# Read the alignment data
df = pd.read_csv('Elevation Survey/alignment1.csv')


def calculate_pipeline_coordinates(df):
    """
    Calculate 3D coordinates of the pipeline based on alignment data.
    Returns arrays of x, y, z coordinates and chainages in km.
    """
    # Initialize starting position
    x, y, z = [0], [0], [df['Ground Elevation (m)'].iloc[0]]
    chainages_m = [df['Chainage (m)'].iloc[0]]
    
    # Current direction in degrees (0 = North, 90 = East)
    current_bearing = 0
    
    for i in range(len(df) - 1):
        # Get current and next chainage in meters
        chainage_current = df['Chainage (m)'].iloc[i]
        chainage_next = df['Chainage (m)'].iloc[i + 1]
        distance = chainage_next - chainage_current
        
        # Update bearing based on deviation
        deviation = df['Deviation (°)'].iloc[i]
        current_bearing += deviation
        
        # Calculate position change (using bearing from North)
        bearing_rad = np.radians(current_bearing)
        
        # Calculate new position
        dx = distance * np.sin(bearing_rad)
        dy = distance * np.cos(bearing_rad)
        
        x.append(x[-1] + dx)
        y.append(y[-1] + dy)
        z.append(df['Ground Elevation (m)'].iloc[i + 1])
        chainages_m.append(chainage_next)
    
    # Convert chainages to km for display
    chainages_km = np.array(chainages_m) / 1000
    
    return np.array(x), np.array(y), np.array(z), chainages_km

# Calculate pipeline path
x, y, z, chainages = calculate_pipeline_coordinates(df)

# Define facilities and BV locations (chainages in km)
facilities = {
    'KBA CPF': {'chainage': 0, 'color': 'red', 'marker': 's', 'size': 200},
    'HRM CPF': {'chainage': chainages[-1], 'color': 'green', 'marker': 's', 'size': 200}
}

# Add BV locations (every 40 km)
bv_locations = {}
for i in range(1, 12):
    chainage_km = i * 40
    if chainage_km <= chainages[-1]:
        bv_locations[f'BV-{i:03d}'] = {
            'chainage': chainage_km, 
            'color': 'blue', 
            'marker': 'o', 
            'size': 100
        }

# Function to find coordinates at a specific chainage
def get_coords_at_chainage(target_chainage, x, y, z, chainages):
    """Interpolate coordinates at a specific chainage."""
    idx = np.searchsorted(chainages, target_chainage)
    if idx >= len(chainages):
        idx = len(chainages) - 1
    if idx == 0:
        return x[0], y[0], z[0]
    
    # Linear interpolation
    c1, c2 = chainages[idx-1], chainages[idx]
    if c2 == c1:
        return x[idx], y[idx], z[idx]
    
    t = (target_chainage - c1) / (c2 - c1)
    xi = x[idx-1] + t * (x[idx] - x[idx-1])
    yi = y[idx-1] + t * (y[idx] - y[idx-1])
    zi = z[idx-1] + t * (z[idx] - z[idx-1])
    return xi, yi, zi

# Create 3D plot with Plotly
fig = go.Figure()

# Plot pipeline with thick line
fig.add_trace(go.Scatter3d(
    x=x, y=y, z=z,
    mode='lines',
    line=dict(color='#888888', width=8),
    name='Pipeline',
    customdata=chainages,
    hovertemplate='<b>Pipeline</b><br>Chainage: %{customdata:.2f} km<br>X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Elevation: %{z:.1f} m<extra></extra>'
))

# Plot KBA CPF (start) - marker on pipeline
xi, yi, zi = get_coords_at_chainage(facilities['KBA CPF']['chainage'], x, y, z, chainages)
fig.add_trace(go.Scatter3d(
    x=[xi], y=[yi], z=[zi],
    mode='markers',
    marker=dict(size=18, color='#FF4444', symbol='square', 
                line=dict(color='white', width=3)),
    showlegend=False,
    hovertemplate='<b>KBA CPF</b><br>Chainage: 0.00 km<br>X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Elevation: %{z:.1f} m<extra></extra>'
))
# Add text label with vertical padding
zi_padded = zi + (z.max() - z.min()) * 0.15
fig.add_trace(go.Scatter3d(
    x=[xi], y=[yi], z=[zi_padded],
    mode='text',
    text=['<b>KBA CPF</b>'],
    textposition='top center',
    textfont=dict(size=16, color='white', family='Courier New, monospace'),
    name='KBA CPF',
    showlegend=True,
    hoverinfo='skip'
))

# Plot HRM CPF (end) - marker on pipeline
xi, yi, zi = get_coords_at_chainage(facilities['HRM CPF']['chainage'], x, y, z, chainages)
fig.add_trace(go.Scatter3d(
    x=[xi], y=[yi], z=[zi],
    mode='markers',
    marker=dict(size=18, color='#44FF44', symbol='square',
                line=dict(color='white', width=3)),
    showlegend=False,
    hovertemplate=f'<b>HRM CPF</b><br>Chainage: {chainages[-1]:.2f} km<br>X: %{{x:.1f}} m<br>Y: %{{y:.1f}} m<br>Elevation: %{{z:.1f}} m<extra></extra>'
))
# Add text label with vertical padding
zi_padded = zi + (z.max() - z.min()) * 0.15
fig.add_trace(go.Scatter3d(
    x=[xi], y=[yi], z=[zi_padded],
    mode='text',
    text=['<b>HRM CPF</b>'],
    textposition='top center',
    textfont=dict(size=16, color='white', family='Courier New, monospace'),
    name='HRM CPF',
    showlegend=True,
    hoverinfo='skip'
))

# Plot Block Valves - markers on pipeline
bv_x, bv_y, bv_z, bv_names, bv_chainages = [], [], [], [], []
vertical_padding = (z.max() - z.min()) * 0.15
for name, props in bv_locations.items():
    xi, yi, zi = get_coords_at_chainage(props['chainage'], x, y, z, chainages)
    bv_x.append(xi)
    bv_y.append(yi)
    bv_z.append(zi)
    bv_names.append(f'<b>{name}</b>')
    bv_chainages.append(props['chainage'])

# Add BV markers
fig.add_trace(go.Scatter3d(
    x=bv_x, y=bv_y, z=bv_z,
    mode='markers',
    marker=dict(size=14, color='#4444FF', symbol='circle',
                line=dict(color='white', width=2.5)),
    showlegend=False,
    customdata=bv_chainages,
    hovertemplate='<b>%{customdata:.0f} km</b><br>X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Elevation: %{z:.1f} m<extra></extra>'
))

# Add BV text labels with vertical padding
bv_z_padded = [z + vertical_padding for z in bv_z]
fig.add_trace(go.Scatter3d(
    x=bv_x, y=bv_y, z=bv_z_padded,
    mode='text',
    text=bv_names,
    textposition='top center',
    textfont=dict(size=14, color='white', family='Courier New, monospace'),
    name='Block Valves',
    showlegend=True,
    hoverinfo='skip'
))

# Calculate aspect ratios for lower vertical scale
x_range = x.max() - x.min()
y_range = y.max() - y.min()
z_range = z.max() - z.min()

# Make vertical scale 1/5th of horizontal scales
aspect_ratio = max(x_range, y_range) / (z_range * 5) if z_range > 0 else 1

# Update layout for dark mode
total_length = chainages[-1]
elevation_change = z[-1] - z[0]

# --- START: Added code for logo ---
# Get the absolute path (same as Solution 1)
SCRIPT_DIR = Path(__file__).parent
logo_path = SCRIPT_DIR / 'assets/In-Salah-Gas-Bordered.png'

# Read the image file using Pillow
logo_pil = Image.open(logo_path)

logo_scale = 0.4

logo_image = go.layout.Image(
    source=logo_pil,  # <-- The BIG change: pass the Image object, not the path
    xref="paper", yref="paper",
    x=0.99, y=0.99,       
    sizex=logo_scale,
    sizey=logo_scale,
    xanchor="right", yanchor="top",
    sizing="contain",      
    layer="above"
)



fig.update_layout(
    title=dict(
        text=f'KBA CPF to HRM CPF Pipeline <br><sub>Total Length: {total_length:.2f} km | Elevation Change: {elevation_change:.1f} m</sub>',
        font=dict(size=28, color='white', family='Courier New, monospace'),
        x=0.5,
        xanchor='center'
    ),
    scene=dict(
        xaxis=dict(
            title='East (m)',
            backgroundcolor='#1a1a1a',
            gridcolor='rgba(0,0,0,0)',
            showgrid=False,
            zeroline=False,
            showline=False,
            showticklabels=False,
            showbackground=False,
            titlefont=dict(color='white', size=14, family='Courier New, monospace'),
        ),
        yaxis=dict(
            title='North (m)',
            backgroundcolor='#1a1a1a',
            gridcolor='rgba(0,0,0,0)',
            showgrid=False,
            zeroline=False,
            showline=False,
            showticklabels=True,
            showbackground=False,
            titlefont=dict(color='white', size=14, family='Courier New, monospace'),
            tickfont=dict(color='white', family='Courier New, monospace')
        ),
        zaxis=dict(
            title='Elevation (m)',
            backgroundcolor='#1a1a1a',
            gridcolor='rgba(0,0,0,0)',
            showgrid=False,
            zeroline=False,
            showline=False,
            showticklabels=True,
            showbackground=False,
            titlefont=dict(color='white', size=14, family='Courier New, monospace'),
            tickfont=dict(color='white', family='Courier New, monospace'),
            tickmode='array',
            tickvals=[z.min(), z.max()],
            ticktext=[f'{z.min():.0f}', f'{z.max():.0f}']
        ),
        aspectmode='manual',
        aspectratio=dict(x=1, y=1, z=0.2),
        camera=dict(
            eye=dict(x=1.5, y=1.5, z=1.2)
        )
    ),
    paper_bgcolor='#0a0a0a',
    plot_bgcolor='#1a1a1a',
    font=dict(color='white', family='Courier New, monospace'),
    showlegend=True,
    legend=dict(
        bgcolor='#2a2a2a',
        bordercolor='#444444',
        borderwidth=1,
        font=dict(color='white', size=12, family='Courier New, monospace')
    ),
    width=1850,
    height=970,
    hovermode='closest',
    images=[logo_image]  # 
)



# Show the plot
fig.show()

print(f"\nPipeline Summary:")
print(f"Total Length: {total_length:.2f} km")
print(f"Start Elevation (KBA CPF): {z[0]:.1f} m")
print(f"End Elevation (HRM CPF): {z[-1]:.1f} m")
print(f"Elevation Change: {elevation_change:.1f} m")
print(f"\nBlock Valve Locations:")
for name, props in bv_locations.items():
    print(f"  {name}: {props['chainage']:.1f} km")