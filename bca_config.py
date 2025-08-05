# BCA (Binary Collision Approximation) Configuration File
# Modify these parameters to customize your simulation

# ===== ION BEAM PARAMETERS =====
n_ions = 10                    # Number of ions to simulate
ion_symbol = 'H'               # Ion species (H, He, Ar, etc.)
target_symbol = 'C'            # Target material (C, Si, Fe, etc.)
ion_energy_eV = 500.0          # Ion energy in eV
impact_parameter = 5.0         # Distance above surface to start ions (Å)

# Beam direction (spherical coordinates)
beam_theta_deg = 30.0          # Polar angle from z-axis (0 = normal incidence)
beam_phi_deg = 45.0            # Azimuthal angle in xy plane

# ===== SUBSTRATE PARAMETERS =====
box_repeats = (6, 6, 3)        # Supercell size (nx, ny, nz)
vacuum = 10.0                  # Vacuum space above substrate (Å)

# ===== SIMULATION PARAMETERS =====
timestep = 1.0                 # MD timestep (fs)
nsteps = 2000                  # Number of MD steps per impact
displacement_threshold = 1.5   # Threshold for displacement detection (Å)
z_sputter_cutoff = 5.0         # Height above surface for sputtering detection (Å)
output_interval = 100          # Steps between output

# ===== ADVANCED OPTIONS =====
sequential_impacts = True      # True: ions hit one by one, False: all at once
cooling_steps = 500            # Steps to cool system between impacts
temperature = 300              # Temperature for thermalization (K)

# ===== MATERIAL PROPERTIES =====
# Lattice constants for common materials (Å)
lattice_constants = {
    'C': 3.6,      # Diamond
    'Si': 5.43,    # Silicon
    'Fe': 2.87,    # Iron (BCC)
    'Cu': 3.61,    # Copper
    'Al': 4.05,    # Aluminum
    'Au': 4.08,    # Gold
    'W': 3.16,     # Tungsten
}

# Crystal structures for common materials
crystal_structures = {
    'C': 'fcc',    # Diamond structure
    'Si': 'diamond', # Diamond structure
    'Fe': 'bcc',   # Body-centered cubic
    'Cu': 'fcc',   # Face-centered cubic
    'Al': 'fcc',   # Face-centered cubic
    'Au': 'fcc',   # Face-centered cubic
    'W': 'bcc',    # Body-centered cubic
}

# ===== PRESET CONFIGURATIONS =====
def get_preset_config(preset_name):
    """Get predefined configuration for common BCA scenarios."""
    
    presets = {
        'hydrogen_implantation': {
            'n_ions': 20,
            'ion_symbol': 'H',
            'target_symbol': 'Si',
            'ion_energy_eV': 1000.0,
            'beam_theta_deg': 0.0,  # Normal incidence
            'beam_phi_deg': 0.0,
            'nsteps': 3000,
            'sequential_impacts': True,
        },
        
        'helium_sputtering': {
            'n_ions': 15,
            'ion_symbol': 'He',
            'target_symbol': 'C',
            'ion_energy_eV': 2000.0,
            'beam_theta_deg': 45.0,  # Oblique incidence
            'beam_phi_deg': 0.0,
            'nsteps': 2500,
            'sequential_impacts': True,
        },
        
        'heavy_ion_damage': {
            'n_ions': 8,
            'ion_symbol': 'Ar',
            'target_symbol': 'Fe',
            'ion_energy_eV': 5000.0,
            'beam_theta_deg': 15.0,
            'beam_phi_deg': 30.0,
            'nsteps': 4000,
            'sequential_impacts': True,
        },
        
        'low_energy_etching': {
            'n_ions': 25,
            'ion_symbol': 'Ar',
            'target_symbol': 'Si',
            'ion_energy_eV': 100.0,
            'beam_theta_deg': 60.0,  # Grazing incidence
            'beam_phi_deg': 0.0,
            'nsteps': 1500,
            'sequential_impacts': True,
        }
    }
    
    if preset_name in presets:
        return presets[preset_name]
    else:
        print(f"Unknown preset: {preset_name}")
        print(f"Available presets: {list(presets.keys())}")
        return {}

# ===== UTILITY FUNCTIONS =====
def validate_config(config):
    """Validate configuration parameters."""
    errors = []
    
    if config.get('n_ions', 0) <= 0:
        errors.append("n_ions must be positive")
    
    if config.get('ion_energy_eV', 0) <= 0:
        errors.append("ion_energy_eV must be positive")
    
    if config.get('timestep', 0) <= 0:
        errors.append("timestep must be positive")
    
    if config.get('nsteps', 0) <= 0:
        errors.append("nsteps must be positive")
    
    if config.get('beam_theta_deg', 0) < 0 or config.get('beam_theta_deg', 0) > 90:
        errors.append("beam_theta_deg must be between 0 and 90 degrees")
    
    if config.get('beam_phi_deg', 0) < 0 or config.get('beam_phi_deg', 0) >= 360:
        errors.append("beam_phi_deg must be between 0 and 360 degrees")
    
    if errors:
        print("Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        return False
    
    return True

def print_config_summary(config):
    """Print a summary of the current configuration."""
    print("="*50)
    print("BCA SIMULATION CONFIGURATION")
    print("="*50)
    print(f"Ion species: {config.get('ion_symbol', 'N/A')}")
    print(f"Target material: {config.get('target_symbol', 'N/A')}")
    print(f"Number of ions: {config.get('n_ions', 'N/A')}")
    print(f"Ion energy: {config.get('ion_energy_eV', 'N/A')} eV")
    print(f"Beam direction: θ={config.get('beam_theta_deg', 'N/A')}°, φ={config.get('beam_phi_deg', 'N/A')}°")
    print(f"Simulation mode: {'Sequential' if config.get('sequential_impacts', True) else 'Simultaneous'} impacts")
    print(f"MD steps per impact: {config.get('nsteps', 'N/A')}")
    print(f"Timestep: {config.get('timestep', 'N/A')} fs")
    print("="*50) 