#!/usr/bin/env python3
"""
BCA (Binary Collision Approximation) Simulation using ASE
Main script for running ion beam simulations with molecular dynamics
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms
from ase.build import bulk
from ase.units import fs
from ase.io import write
import torch
import torch._dynamo

# Import configuration
from bca_config import *

# Import MACE calculator
try:
    from mace.calculators import mace_mp
    MACE_AVAILABLE = True
except ImportError:
    print("Warning: MACE calculator not available. Using EMT calculator instead.")
    from ase.calculators.emt import EMT
    MACE_AVAILABLE = False

torch._dynamo.config.suppress_errors = True


def get_beam_direction(theta_deg, phi_deg):
    """Calculate beam direction vector from spherical coordinates."""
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
    """Detect atoms that have moved beyond a threshold distance."""
    final_pos = substrate.get_positions()
    dists = np.linalg.norm(final_pos - initial_pos, axis=1)
    moved = np.where(dists > threshold)[0]
    return moved, dists[moved]


def analyze_damage_depth(substrate, initial_pos, z_bins=50):
    """Analyze damage as a function of depth."""
    final_pos = substrate.get_positions()
    initial_z = initial_pos[:, 2]
    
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


def thermalize_system(atoms, temperature, steps, timestep):
    """Thermalize the system using Langevin dynamics."""
    if steps <= 0:
        return
    
    from ase.md.langevin import Langevin
    
    # Set up Langevin dynamics for thermalization
    dyn = Langevin(atoms, timestep * fs, temperature_K=temperature, friction=0.01)
    
    print(f"Thermalizing system to {temperature} K for {steps} steps...")
    for step in range(steps):
        dyn.run(1)
        if step % 100 == 0:
            print(f"Thermalization step {step}/{steps}")
    
    # Remove velocities after thermalization
    atoms.set_velocities(np.zeros_like(atoms.get_velocities()))


def simulate_single_impact(substrate, ion_symbol, ion_energy_eV, impact_pos, beam_dir, 
                          timestep, nsteps, output_interval, calc):
    """Simulate a single ion impact."""
    # Create single ion
    ion_mass = Atoms(ion_symbol)[0].mass
    v_mag = np.sqrt(2 * ion_energy_eV * 1.60218e-19 / (ion_mass * 1.66054e-27)) * 1e10
    
    ion = Atoms(ion_symbol, positions=[impact_pos], velocities=[v_mag * beam_dir])
    
    # Combine with substrate
    system = substrate + ion
    
    # Set calculator
    system.calc = calc
    
    # Run MD
    from ase.md.verlet import VelocityVerlet
    dyn = VelocityVerlet(system, timestep * fs)
    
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


def run_bca_simulation(config):
    """Run the BCA simulation with given configuration."""
    
    # Validate configuration
    if not validate_config(config):
        print("Configuration validation failed. Exiting.")
        return None
    
    # Print configuration summary
    print_config_summary(config)
    
    # Extract parameters
    n_ions = config['n_ions']
    ion_symbol = config['ion_symbol']
    target_symbol = config['target_symbol']
    ion_energy_eV = config['ion_energy_eV']
    impact_parameter = config['impact_parameter']
    beam_theta_deg = config['beam_theta_deg']
    beam_phi_deg = config['beam_phi_deg']
    box_repeats = config['box_repeats']
    vacuum = config['vacuum']
    timestep = config['timestep']
    nsteps = config['nsteps']
    displacement_threshold = config['displacement_threshold']
    z_sputter_cutoff = config['z_sputter_cutoff']
    output_interval = config['output_interval']
    sequential_impacts = config['sequential_impacts']
    cooling_steps = config['cooling_steps']
    temperature = config['temperature']
    
    # Set up calculator
    if MACE_AVAILABLE:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        calc = mace_mp(model="medium", dispersion=True, default_dtype="float32", device=device.type)
    else:
        calc = EMT()
    
    # Build substrate
    print("Building substrate...")
    lattice_a = lattice_constants.get(target_symbol, 3.6)
    crystal_struct = crystal_structures.get(target_symbol, 'fcc')
    
    if crystal_struct == 'diamond':
        substrate = bulk(target_symbol, 'diamond', a=lattice_a).repeat(box_repeats)
    else:
        substrate = bulk(target_symbol, crystal_struct, a=lattice_a).repeat(box_repeats)
    
    substrate.center(vacuum=vacuum, axis=2)
    initial_positions = substrate.get_positions().copy()
    substrate.calc = calc
    
    # Initial thermalization
    thermalize_system(substrate, temperature, 1000, timestep)
    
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
                timestep, nsteps, output_interval, calc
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
                thermalize_system(substrate, temperature, cooling_steps, timestep)
    
    else:
        # Simultaneous impact approach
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
        
        # MD run
        from ase.md.verlet import VelocityVerlet
        dyn = VelocityVerlet(system, timestep * fs)
        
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
    
    # Final Analysis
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
    
    # Damage Depth Analysis
    print(f"\n--- Damage Depth Analysis ---")
    z_centers, damage_profile = analyze_damage_depth(substrate, initial_positions)
    
    # Plot damage profile
    plt.figure(figsize=(10, 6))
    plt.plot(z_centers, damage_profile, 'b-', linewidth=2)
    plt.xlabel('Depth (Å)')
    plt.ylabel('Cumulative Displacement (Å)')
    plt.title(f'Damage Depth Profile - {ion_symbol} → {target_symbol}')
    plt.grid(True, alpha=0.3)
    plt.savefig('damage_profile.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Damage profile saved to 'damage_profile.png'")
    
    # Save final structure
    write('final.xyz', substrate)
    print(f"\nFinal structure written to 'final.xyz'")
    
    # Save detailed results
    if sequential_impacts:
        np.savez('bca_results.npz',
                 impact_results=impact_results,
                 damage_profile=damage_profile,
                 z_centers=z_centers,
                 total_sputtered=total_sputtered,
                 total_displaced=total_displaced,
                 energy_deposition=energy_deposition,
                 config=config)
        print("Detailed results saved to 'bca_results.npz'")
    
    print("\nBCA simulation completed successfully!")
    
    return {
        'total_sputtered': total_sputtered,
        'total_displaced': total_displaced,
        'impact_results': impact_results,
        'damage_profile': damage_profile,
        'z_centers': z_centers
    }


def main():
    """Main function with command-line interface."""
    parser = argparse.ArgumentParser(description='BCA Simulation using ASE')
    parser.add_argument('--preset', type=str, help='Use preset configuration')
    parser.add_argument('--ions', type=int, help='Number of ions')
    parser.add_argument('--energy', type=float, help='Ion energy (eV)')
    parser.add_argument('--target', type=str, help='Target material')
    parser.add_argument('--ion-species', type=str, help='Ion species')
    parser.add_argument('--theta', type=float, help='Beam polar angle (degrees)')
    parser.add_argument('--phi', type=float, help='Beam azimuthal angle (degrees)')
    parser.add_argument('--simultaneous', action='store_true', help='Use simultaneous impacts')
    
    args = parser.parse_args()
    
    # Start with default configuration
    config = {
        'n_ions': n_ions,
        'ion_symbol': ion_symbol,
        'target_symbol': target_symbol,
        'ion_energy_eV': ion_energy_eV,
        'impact_parameter': impact_parameter,
        'beam_theta_deg': beam_theta_deg,
        'beam_phi_deg': beam_phi_deg,
        'box_repeats': box_repeats,
        'vacuum': vacuum,
        'timestep': timestep,
        'nsteps': nsteps,
        'displacement_threshold': displacement_threshold,
        'z_sputter_cutoff': z_sputter_cutoff,
        'output_interval': output_interval,
        'sequential_impacts': sequential_impacts,
        'cooling_steps': cooling_steps,
        'temperature': temperature,
    }
    
    # Apply preset if specified
    if args.preset:
        preset_config = get_preset_config(args.preset)
        if preset_config:
            config.update(preset_config)
            print(f"Applied preset: {args.preset}")
    
    # Override with command-line arguments
    if args.ions:
        config['n_ions'] = args.ions
    if args.energy:
        config['ion_energy_eV'] = args.energy
    if args.target:
        config['target_symbol'] = args.target
    if args.ion_species:
        config['ion_symbol'] = args.ion_species
    if args.theta is not None:
        config['beam_theta_deg'] = args.theta
    if args.phi is not None:
        config['beam_phi_deg'] = args.phi
    if args.simultaneous:
        config['sequential_impacts'] = False
    
    # Run simulation
    results = run_bca_simulation(config)
    
    if results:
        print(f"\nSimulation completed successfully!")
        print(f"Results: {results['total_sputtered']} sputtered, {results['total_displaced']} displaced atoms")


if __name__ == "__main__":
    main() 