import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT  # Replace with LAMMPSCalculator for realism
from ase.md.verlet import VelocityVerlet
from ase.units import fs
from ase.io import write

import os
import argparse
import torch
import torch._dynamo
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

from ase import units
from ase.io import read, write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.langevin import Langevin
from ase.md.verlet import VelocityVerlet
from ase.md import MDLogger

from mace.calculators import mace_mp

torch._dynamo.config.suppress_errors = True

# -------------------- Config --------------------
n_ions = 10
ion_symbol = 'H'
target_symbol = 'C'
ion_energy_eV = 500.0
impact_parameter = 5.0
beam_theta_deg = 30.0  # polar angle from z-axis (0 = normal incidence)
beam_phi_deg = 45.0    # azimuthal angle in xy plane
box_repeats = (6, 6, 3)
vacuum = 10.0
timestep = 1 * fs
nsteps = 2000
displacement_threshold = 1.5  # in Å
z_sputter_cutoff = 5.0        # Å above box top
output_interval = 100
sequential_impacts = True  # Whether to simulate ions sequentially or simultaneously
cooling_steps = 500  # Steps to cool system between impacts
temperature = 300  # K, for thermalization
# ------------------------------------------------


def get_beam_direction(theta_deg, phi_deg):
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)
    return np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        -np.cos(theta)
    ])


def detect_sputtered_atoms(atoms, z_cutoff, symbol, z_top):
    """Identify atoms of a specific type that have escaped above the substrate."""
    positions = atoms.get_positions()
    symbols = atoms.get_chemical_symbols()
    return [(i, sym, pos[2]) for i, (sym, pos) in enumerate(zip(symbols, positions))
            if sym == symbol and pos[2] > z_top + z_cutoff]


def detect_displacements(substrate, initial_pos, threshold):
    final_pos = substrate.get_positions()
    dists = np.linalg.norm(final_pos - initial_pos, axis=1)
    moved = np.where(dists > threshold)[0]
    return moved, dists[moved]


def analyze_damage_depth(substrate, initial_pos, z_bins=50):
    """Analyze damage as a function of depth."""
    final_pos = substrate.get_positions()
    initial_z = initial_pos[:, 2]
    final_z = final_pos[:, 2]
    
    # Calculate displacement magnitude
    displacements = np.linalg.norm(final_pos - initial_pos, axis=1)
    
    # Create depth bins
    z_min, z_max = np.min(initial_z), np.max(initial_z)
    z_edges = np.linspace(z_min, z_max, z_bins + 1)
    z_centers = (z_edges[:-1] + z_edges[1:]) / 2
    
    # Bin the data
    damage_profile = np.zeros(z_bins)
    for i, z in enumerate(initial_z):
        bin_idx = np.digitize(z, z_edges) - 1
        if 0 <= bin_idx < z_bins:
            damage_profile[bin_idx] += displacements[i]
    
    return z_centers, damage_profile


def thermalize_system(atoms, temperature, steps):
    """Thermalize the system using Langevin dynamics."""
    if steps <= 0:
        return
    
    # Set up Langevin dynamics for thermalization
    dyn = Langevin(atoms, timestep, temperature_K=temperature, friction=0.01)
    
    print(f"Thermalizing system to {temperature} K for {steps} steps...")
    for step in range(steps):
        dyn.run(1)
        if step % 100 == 0:
            print(f"Thermalization step {step}/{steps}")
    
    # Remove velocities after thermalization
    atoms.set_velocities(np.zeros_like(atoms.get_velocities()))


def simulate_single_impact(substrate, ion_symbol, ion_energy_eV, impact_pos, beam_dir, 
                          timestep, nsteps, output_interval):
    """Simulate a single ion impact."""
    # Create single ion
    ion_mass = Atoms(ion_symbol)[0].mass
    v_mag = np.sqrt(2 * ion_energy_eV * 1.60218e-19 / (ion_mass * 1.66054e-27)) * 1e10
    
    ion = Atoms(ion_symbol, positions=[impact_pos], velocities=[v_mag * beam_dir])
    
    # Combine with substrate
    system = substrate + ion
    
    # Set calculator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calc = mace_mp(model="medium", dispersion=True, default_dtype="float32", device=device.type)
    system.calc = calc
    
    # Run MD
    dyn = VelocityVerlet(system, timestep)
    
    # Track energy evolution
    energies = []
    def track_energy():
        epot = system.get_potential_energy()
        ekin = system.get_kinetic_energy()
        energies.append((dyn.nsteps, epot, ekin, epot + ekin))
    
    dyn.attach(track_energy, interval=output_interval)
    
    # Run simulation
    dyn.run(nsteps)
    
    # Extract final substrate state
    final_substrate = system[:-1]  # Remove ion
    final_substrate.calc = calc
    
    return final_substrate, energies


# --- Build substrate ---
print("Building substrate...")
substrate = bulk(target_symbol, 'fcc', a=3.6).repeat(box_repeats)
substrate.center(vacuum=vacuum, axis=2)
initial_positions = substrate.get_positions().copy()

# Set up calculator
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
calc = mace_mp(model="medium", dispersion=True, default_dtype="float32", device=device.type)
substrate.calc = calc

# Initial thermalization
thermalize_system(substrate, temperature, 1000)

# Get cell dimensions
cell = substrate.get_cell()
xlim, ylim = cell[0, 0], cell[1, 1]
z_top = cell[2, 2]

# Prepare beam direction
beam_dir = get_beam_direction(beam_theta_deg, beam_phi_deg)

# Statistics tracking
impact_results = []
total_sputtered = 0
total_displaced = 0
energy_deposition = []

if sequential_impacts:
    print(f"Simulating {n_ions} sequential ion impacts...")
    
    for ion_idx in range(n_ions):
        print(f"\n--- Ion Impact {ion_idx + 1}/{n_ions} ---")
        
        # Random impact position
        x = np.random.uniform(0, xlim)
        y = np.random.uniform(0, ylim)
        z = z_top + impact_parameter
        impact_pos = [x, y, z]
        
        # Store initial state
        initial_pos = substrate.get_positions().copy()
        initial_energy = substrate.get_potential_energy()
        
        # Simulate impact
        substrate, energies = simulate_single_impact(
            substrate, ion_symbol, ion_energy_eV, impact_pos, beam_dir,
            timestep, nsteps, output_interval
        )
        
        # Analyze results
        sputtered = detect_sputtered_atoms(substrate, z_sputter_cutoff, target_symbol, z_top)
        displaced_atoms, disp_vals = detect_displacements(substrate, initial_pos, displacement_threshold)
        
        final_energy = substrate.get_potential_energy()
        energy_deposited = final_energy - initial_energy
        
        # Store results
        impact_results.append({
            'ion_idx': ion_idx,
            'impact_pos': impact_pos,
            'sputtered_count': len(sputtered),
            'displaced_count': len(displaced_atoms),
            'energy_deposited': energy_deposited,
            'energies': energies
        })
        
        total_sputtered += len(sputtered)
        total_displaced += len(displaced_atoms)
        energy_deposition.append(energy_deposited)
        
        print(f"  Sputtered: {len(sputtered)} atoms")
        print(f"  Displaced: {len(displaced_atoms)} atoms")
        print(f"  Energy deposited: {energy_deposited:.3f} eV")
        
        # Cool system between impacts
        if ion_idx < n_ions - 1:  # Don't cool after last impact
            thermalize_system(substrate, temperature, cooling_steps)

else:
    # Original simultaneous impact approach
    print(f"Simulating {n_ions} simultaneous ion impacts...")
    
    # Prepare ions
    ion_positions = []
    ion_velocities = []
    
    for _ in range(n_ions):
        x = np.random.uniform(0, xlim)
        y = np.random.uniform(0, ylim)
        z = z_top + impact_parameter
        ion_positions.append([x, y, z])
        
        ion_mass = Atoms(ion_symbol)[0].mass
        v_mag = np.sqrt(2 * ion_energy_eV * 1.60218e-19 / (ion_mass * 1.66054e-27)) * 1e10
        ion_velocities.append(v_mag * beam_dir)
    
    ions = Atoms(ion_symbol * n_ions,
                 positions=ion_positions,
                 velocities=ion_velocities,
                 cell=cell,
                 pbc=(False, False, False))
    
    # Combine systems
    system = substrate + ions
    system.calc = calc
    ions.calc = calc
    
    # Initial energy report
    initial_ekin_ions = ions.get_kinetic_energy()
    initial_epot_substrate = substrate.get_potential_energy()
    initial_ekin_substrate = substrate.get_kinetic_energy()
    initial_total_energy = system.get_total_energy()
    
    # MD run
    dyn = VelocityVerlet(system, timestep)
    
    def print_status():
        epot = system.get_potential_energy()
        ekin = system.get_kinetic_energy()
        print(f"Step {dyn.nsteps:4d} | E_tot = {epot+ekin:.3f} eV (E_pot = {epot:.3f}, E_kin = {ekin:.3f})")
    
    dyn.attach(print_status, interval=output_interval)
    dyn.attach(lambda: write('traj.xyz', system, append=True), interval=output_interval)
    
    print("Running MD...")
    dyn.run(nsteps)
    print("MD Finished.")
    
    # Final analysis
    substrate = system[:-n_ions]  # Remove ions
    sputtered = detect_sputtered_atoms(system, z_sputter_cutoff, target_symbol, z_top)
    displaced_atoms, disp_vals = detect_displacements(substrate, initial_positions, displacement_threshold)
    
    total_sputtered = len(sputtered)
    total_displaced = len(displaced_atoms)

# --- Final Analysis ---
print("\n" + "="*50)
print("BCA SIMULATION RESULTS")
print("="*50)

print(f"\n--- Overall Statistics ---")
print(f"Total ions: {n_ions}")
print(f"Total sputtered atoms: {total_sputtered}")
print(f"Total displaced atoms: {total_displaced}")
print(f"Average sputter yield: {total_sputtered/n_ions:.3f} atoms/ion")
print(f"Average displacement yield: {total_displaced/n_ions:.3f} atoms/ion")

if sequential_impacts and impact_results:
    print(f"\n--- Per-Impact Statistics ---")
    sputter_yields = [r['sputtered_count'] for r in impact_results]
    displacement_yields = [r['displaced_count'] for r in impact_results]
    
    print(f"Sputter yield range: {min(sputter_yields)} - {max(sputter_yields)} atoms/ion")
    print(f"Displacement yield range: {min(displacement_yields)} - {max(displacement_yields)} atoms/ion")
    print(f"Average energy deposition: {np.mean(energy_deposition):.3f} ± {np.std(energy_deposition):.3f} eV")

# --- Damage Depth Analysis ---
print(f"\n--- Damage Depth Analysis ---")
z_centers, damage_profile = analyze_damage_depth(substrate, initial_positions)

# Plot damage profile
plt.figure(figsize=(10, 6))
plt.plot(z_centers, damage_profile, 'b-', linewidth=2)
plt.xlabel('Depth (Å)')
plt.ylabel('Cumulative Displacement (Å)')
plt.title('Damage Depth Profile')
plt.grid(True, alpha=0.3)
plt.savefig('damage_profile.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"Damage profile saved to 'damage_profile.png'")

# --- Save final structure ---
write('final.xyz', substrate)
print(f"\nFinal structure written to 'final.xyz'")

# --- Save detailed results ---
if sequential_impacts:
    np.savez('bca_results.npz',
             impact_results=impact_results,
             damage_profile=damage_profile,
             z_centers=z_centers,
             total_sputtered=total_sputtered,
             total_displaced=total_displaced,
             energy_deposition=energy_deposition)
    print("Detailed results saved to 'bca_results.npz'")

print("\nBCA simulation completed successfully!")