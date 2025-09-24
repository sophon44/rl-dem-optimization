# -*- coding: utf-8 -*-
import warp as wp
import numpy as np
from scipy.optimize import root_scalar

from .physics.hertzian_normal import (
    hertzian_normal_force,
    get_equivalent_young_modulus,
    get_equivalent_radius,
    get_equivalent_mass,
    get_hertzian_stiffness
)
from .physics.mindlin_tangential import (
    mindlin_tangential_force,
    TangentContactState
)
from .physics.linear_spring_rolling_resistance import (
    linear_spring_rolling_resistance_torque,
    RollingContactState
)


@wp.struct
class ContactState:
    """Contact data structure for DEM simulations"""
    normal: wp.vec3                            # Normal vector
    tangent_state: TangentContactState         # Tangential contact state
    rolling_state: RollingContactState         # Rolling contact state
    active: int                                # Whether contact is active (0 or 1)
    contact_age: int                           # Age of the contact in timesteps
    particle_idx: int                           # Index of the other particle (-1 for ground)

    def __init__(self):
        self.normal = wp.vec3(0.0, 0.0, 0.0)
        self.tangent_state = TangentContactState()
        self.rolling_state = RollingContactState()
        self.active = 0
        self.contact_age = 0
        self.particle_idx = -1


@wp.func
def compute_contact_forces(
    n: wp.vec3,
    s_n: float,
    v_rel: wp.vec3,
    contact: ContactState,
    youngs_modulus: float,
    boundary_youngs_modulus: float,
    poisson_ratio: float,
    mass_i: float,
    mass_j: float,
    restitution: float,
    boundary_friction_static: float,
    boundary_friction_dynamic: float,
    particle_friction_static: float,
    particle_friction_dynamic: float,
    eta: float,
    r_i: float,
    r_j: float,
    dt: float,
    use_jkr: int = 0,
    surface_energy: float = 0.0
) -> tuple[wp.vec3, wp.vec3]:
    """Compute both normal and tangential forces for a contact."""
    # No overlap -> contact inactive.  Important: also reset any stored
    # tangential displacement or rolling moment so that a new contact starts
    # from a clean state; otherwise stale history can keep a contact in the
    # sliding regime long after bodies separate and re-impact.
    if s_n <= 0.0:
        contact.active = 0
        contact.contact_age = 0
        contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
        contact.tangent_state.sliding = 0
        contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
        contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
        return wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)
    
    if contact.active == 0:
        contact.contact_age = 1
        contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
        contact.tangent_state.sliding = 0
        contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
        contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
    else:
        contact.contact_age = contact.contact_age + 1
    
    R_star = float(0.0)
    m_star = float(0.0)
    
    if contact.particle_idx < 0:
        E_star = get_equivalent_young_modulus(
            youngs_modulus, boundary_youngs_modulus,
            poisson_ratio, poisson_ratio
        )
        R_star = get_equivalent_radius(r_i * 2.0)
        m_star = get_equivalent_mass(mass_i)
    else:
        E_star = get_equivalent_young_modulus(
            youngs_modulus, youngs_modulus,
            poisson_ratio, poisson_ratio
        )
        R_star = get_equivalent_radius(r_i * 2.0, r_j * 2.0)
        m_star = get_equivalent_mass(mass_i, mass_j)
    
    
    normal_vel = wp.dot(v_rel, n)
    s_n_dot = -normal_vel
    
    fn = hertzian_normal_force(
        n=n,
        s_n=s_n,
        s_n_dot=s_n_dot,
        E_star=E_star,
        R_star=R_star,
        m_star=m_star,
        eta=eta,
        use_jkr=use_jkr,
        surface_energy=surface_energy,
        poisson_ratio=poisson_ratio
    )
    
    if contact.contact_age > 5:
        k_H = get_hertzian_stiffness(E_star, R_star)
        C_n = 2.0 * eta * wp.sqrt(m_star * k_H)
        F_viscous = C_n * s_n_dot
        fn += n * F_viscous
        if use_jkr == 0:
            Fn_scalar = wp.dot(fn, n)
            if Fn_scalar < 0.0:
                fn = wp.vec3(0.0, 0.0, 0.0)
    
    vt = v_rel - n * normal_vel # Tangential component of relative velocity
    Fn_mag = wp.length(fn)
    
    if contact.particle_idx < 0:
        ft = mindlin_tangential_force(
            n=n,
            vt=vt,
            Fn_mag=Fn_mag,
            mu_s=boundary_friction_static,
            mu_d=boundary_friction_dynamic,
            m_star=m_star,
            e=restitution,
            E1=youngs_modulus,
            E2=boundary_youngs_modulus,
            v1=poisson_ratio,
            v2=poisson_ratio,
            R_star=R_star,
            s_n=s_n,
            dt=dt,
            state=contact.tangent_state
        )
    else:
        ft = mindlin_tangential_force(
            n=n,
            vt=vt,
            Fn_mag=Fn_mag,
            mu_s=particle_friction_static,
            mu_d=particle_friction_dynamic,
            m_star=m_star,
            e=restitution,
            E1=youngs_modulus,
            E2=youngs_modulus,
            v1=poisson_ratio,
            v2=poisson_ratio,
            R_star=R_star,
            s_n=s_n,
            dt=dt,
            state=contact.tangent_state
        )
    
    contact.active = 1
    return fn, ft


@wp.func
def compute_relative_velocity(
    v_i: wp.vec3,
    v_j: wp.vec3,
    omega_i: wp.vec3,
    omega_j: wp.vec3,
    R_ci: float,
    R_cj: float,
    n_ij: wp.vec3
) -> wp.vec3:
    """Compute relative velocity at contact point."""
    r_ci = -n_ij * R_ci
    r_cj = n_ij * R_cj
    
    v_rot_i = wp.cross(omega_i, r_ci)
    v_rot_j = wp.cross(omega_j, r_cj)
    
    v_contact_i = v_i + v_rot_i
    v_contact_j = v_j + v_rot_j
    
    return v_contact_i - v_contact_j


def calculate_damping_ratio(restitution: float) -> float:
    """Calculate damping ratio η from coefficient of restitution ε."""
    def restitution_eq(eta: float) -> float:
        if eta <= 1.0/np.sqrt(2.0):
            term = np.pi - np.arctan(2.0*eta*np.sqrt(1.0-eta*eta)/(1.0-2.0*eta*eta))
            eps = np.exp(-eta/np.sqrt(1.0-eta*eta) * term)
        elif eta <= 1.0:
            term = np.arctan(2.0*eta*np.sqrt(1.0-eta*eta)/(2.0*eta*eta-1.0))
            eps = np.exp(-eta/np.sqrt(1.0-eta*eta) * term)
        else:
            term = np.log((eta + np.sqrt(eta*eta - 1.0)) / (eta - np.sqrt(eta*eta - 1.0)))
            eps = np.exp(-eta / np.sqrt(eta*eta - 1.0) * term)
        return eps - restitution
    
    result = root_scalar(restitution_eq, bracket=[0.01, 3.0])
    return result.root


@wp.kernel
def calculate_particle_mass(
    radii: wp.array(dtype=wp.float32),
    density: float,
    mass: wp.array(dtype=wp.float32),
    offset: int = 0
):
    tid = wp.tid()
    idx = tid + offset
    volume = 4.0/3.0 * wp.pi * radii[idx] * radii[idx] * radii[idx]
    mass[idx] = density * volume


@wp.kernel
def calculate_particle_inertia(
    mass: wp.array(dtype=wp.float32),
    radii: wp.array(dtype=wp.float32),
    inertia: wp.array(dtype=wp.float32),
    offset: int = 0
):
    tid = wp.tid()
    idx = tid + offset
    inertia[idx] = 2.0/5.0 * mass[idx] * radii[idx] * radii[idx]


@wp.kernel
def apply_forces(
    grid: wp.uint64,
    particle_x: wp.array(dtype=wp.vec3),
    particle_v: wp.array(dtype=wp.vec3),
    particle_omega: wp.array(dtype=wp.vec3),
    particle_f: wp.array(dtype=wp.vec3),
    particle_torque: wp.array(dtype=wp.vec3),
    particle_mass: wp.array(dtype=wp.float32),
    particle_radii: wp.array(dtype=wp.float32),
    contact_states: wp.array(dtype=ContactState),
    num_particles: int,
    max_contacts_per_particle: int,
    youngs_modulus: float,
    boundary_youngs_modulus: float,
    poisson_ratio: float,
    boundary_friction_static: float,
    boundary_friction_dynamic: float,
    particle_friction_static: float,
    particle_friction_dynamic: float,
    restitution: float,
    damping: float,
    rolling_resistance: float,
    tangential_stiffness_ratio: float,
    dt: float,
    use_jkr: int = 0,
    surface_energy: float = 0.0,
    periodic_width: float = 0.0
):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)

    if i >= num_particles:
        return

    x_i = particle_x[i]
    v_i = particle_v[i]
    omega_i = particle_omega[i]
    mass_i = particle_mass[i]
    radius_i = particle_radii[i]

    # Ground contact
    n_ij = wp.vec3(0.0, 1.0, 0.0)
    height = wp.dot(n_ij, x_i)

    if height < radius_i:
        overlap = radius_i - height
        R_ci = radius_i - overlap/2.0

        contact_idx = i * max_contacts_per_particle + 0
        if contact_idx >= contact_states.shape[0]:
            return
        
        contact = contact_states[contact_idx]
        # Reset tangential state if this is a new ground contact (was previously inactive)
        if contact.active == 0:
            contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
            contact.tangent_state.sliding = 0
            contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
            contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
        contact.particle_idx = -1
        contact.active = 1
        contact.normal = n_ij

        contact_point_rel = -n_ij * R_ci
        v_rel_boundary = compute_relative_velocity(
            v_i, wp.vec3(0.0, 0.0, 0.0),      # ground velocity = 0
            omega_i, wp.vec3(0.0, 0.0, 0.0),  # ground angular velocity = 0  
            R_ci, R_ci,                       # use same contact radius for consistency
            n_ij
        )

        fn, ft = compute_contact_forces(
            n=n_ij,
            s_n=overlap,
            v_rel=v_rel_boundary,
            contact=contact,
            youngs_modulus=youngs_modulus,
            boundary_youngs_modulus=boundary_youngs_modulus,
            poisson_ratio=poisson_ratio,
            mass_i=mass_i,
            mass_j=-1.0,
            restitution=restitution,
            boundary_friction_static=boundary_friction_static,
            boundary_friction_dynamic=boundary_friction_dynamic,
            particle_friction_static=particle_friction_static,
            particle_friction_dynamic=particle_friction_dynamic,
            eta=damping,
            r_i=radius_i,
            r_j=-1.0,
            dt=dt,
            use_jkr=use_jkr,
            surface_energy=surface_energy
        )

        wp.atomic_add(particle_f, i, fn + ft)
        wp.atomic_add(particle_torque, i, wp.cross(contact_point_rel, ft))
        
        Fn_mag = wp.length(fn)
        if contact.particle_idx < 0:
            E_star = get_equivalent_young_modulus(
                youngs_modulus, boundary_youngs_modulus,
                poisson_ratio, poisson_ratio
            )
            R_star = get_equivalent_radius(radius_i * 2.0)
        
        Mr = linear_spring_rolling_resistance_torque(
            omega_rel=omega_i,
            Rr=R_ci,
            Fn_mag=Fn_mag,
            E1=youngs_modulus,
            E2=boundary_youngs_modulus,
            L1=radius_i * 2.0,
            mu_r=rolling_resistance,
            dt=dt,
            rK=tangential_stiffness_ratio,
            state=contact.rolling_state,
            L2=-1.0
        )
        wp.atomic_add(particle_torque, i, Mr)
        contact_states[contact_idx] = contact
    else:
        # No ground contact - clear if it exists
        contact_idx = i * max_contacts_per_particle + 0
        if contact_idx < contact_states.shape[0]:
            contact = contact_states[contact_idx]
            if contact.active == 1:
                contact.active = 0
                contact.particle_idx = -1
                contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
                contact.tangent_state.sliding = 0
                contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
                contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)

    # Particle-particle collisions
    neighbors = wp.hash_grid_query(grid, x_i, radius_i * 2.2)
    
    for j in neighbors:
        if j <= i or j >= num_particles:
            continue

        dx = x_i - particle_x[j]
        d = wp.length(dx)
        radius_j = particle_radii[j]
        sum_radii = radius_i + radius_j

        if d > 0.0 and d < sum_radii:
            n_ij = dx / d
            overlap = sum_radii - d
            R_ci = radius_i - overlap/2.0
            R_cj = radius_j - overlap/2.0

            contact_idx = int(-1)

            # Prefer reusing an existing slot for this particle pair to preserve tangential history
            for slot in range(2, max_contacts_per_particle):
                test_idx = i * max_contacts_per_particle + slot
                if test_idx < contact_states.shape[0] and contact_idx < 0:
                    test_contact = contact_states[test_idx]
                    if test_contact.particle_idx == j:
                        contact_idx = test_idx

            # If not found, look for first available slot
            if contact_idx < 0:
                for slot in range(2, max_contacts_per_particle):
                    test_idx = i * max_contacts_per_particle + slot
                    if test_idx < contact_states.shape[0] and contact_idx < 0:
                        test_contact = contact_states[test_idx]
                        if test_contact.active == 0:
                            contact_idx = test_idx
            
            # Skip if no slot available
            if contact_idx < 0 or contact_idx >= contact_states.shape[0]:
                continue

            # Use R_ci and R_cj for both force calculation and rolling resistance
            v_rel_particle = compute_relative_velocity(
                v_i, particle_v[j],
                omega_i, particle_omega[j],
                R_ci, R_cj,
                n_ij
            )

            contact = contact_states[contact_idx]
            # Reset state if this slot was previously used for another pair
            if contact.particle_idx != j:
                contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
                contact.tangent_state.sliding = 0
                contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
                contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
            contact.particle_idx = j
            contact.active = 1
            contact.normal = n_ij

            fn, ft = compute_contact_forces(
                n=n_ij,
                s_n=overlap,
                v_rel=v_rel_particle,
                contact=contact,
                youngs_modulus=youngs_modulus,
                boundary_youngs_modulus=boundary_youngs_modulus,
                poisson_ratio=poisson_ratio,
                mass_i=mass_i,
                mass_j=particle_mass[j],
                restitution=restitution,
                boundary_friction_static=boundary_friction_static,
                boundary_friction_dynamic=boundary_friction_dynamic,
                particle_friction_static=particle_friction_static,
                particle_friction_dynamic=particle_friction_dynamic,
                eta=damping,
                r_i=radius_i,
                r_j=radius_j,
                dt=dt,
                use_jkr=use_jkr,
                surface_energy=surface_energy
            )

            wp.atomic_add(particle_f, i, fn + ft)
            wp.atomic_add(particle_f, j, -(fn + ft))

            contact_point_i = -n_ij * R_ci
            contact_point_j = n_ij * R_cj
            wp.atomic_add(particle_torque, i, wp.cross(contact_point_i, ft))
            wp.atomic_add(particle_torque, j, wp.cross(contact_point_j, -ft))
            
            Fn_mag = wp.length(fn)
            omega_rel_i = omega_i - particle_omega[j]
            omega_rel_normal_component = wp.dot(omega_rel_i, n_ij) * n_ij
            omega_rel_tangent = omega_rel_i - omega_rel_normal_component
            
            Mr_i = linear_spring_rolling_resistance_torque(
                omega_rel=omega_rel_tangent,
                Rr=R_ci,
                Fn_mag=Fn_mag,
                E1=youngs_modulus,
                E2=youngs_modulus,
                L1=radius_i * 2.0,
                mu_r=rolling_resistance,
                dt=dt,
                rK=tangential_stiffness_ratio,
                state=contact.rolling_state,
                L2=radius_j * 2.0
            )
            wp.atomic_add(particle_torque, i, Mr_i)
            wp.atomic_add(particle_torque, j, -Mr_i)
            
            contact_states[contact_idx] = contact
        else:
            # No overlap - clear any existing contact between i and j
            for slot in range(2, max_contacts_per_particle):
                test_idx = i * max_contacts_per_particle + slot
                if test_idx < contact_states.shape[0]:
                    test_contact = contact_states[test_idx]
                    if test_contact.active == 1 and test_contact.particle_idx == j:
                        # Clear the contact
                        test_contact.active = 0
                        test_contact.particle_idx = -1
                        test_contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
                        test_contact.tangent_state.sliding = 0
                        test_contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
                        test_contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
                        contact_states[test_idx] = test_contact
    
    # Periodic boundary conditions
    if periodic_width > 0.0:
        half_width = periodic_width / 2.0
        search_radius = radius_i * 2.2
        
        if x_i[2] > half_width - search_radius:
            ghost_pos = wp.vec3(x_i[0], x_i[1], x_i[2] - periodic_width)
            ghost_neighbors = wp.hash_grid_query(grid, ghost_pos, search_radius)
            
            for j in ghost_neighbors:
                if j <= i or j >= num_particles:
                    continue
                
                dx = ghost_pos - particle_x[j]
                d = wp.length(dx)
                radius_j = particle_radii[j]
                sum_radii = radius_i + radius_j
                
                if d > 0.0 and d < sum_radii:
                    n_ij = dx / d
                    overlap = sum_radii - d
                    
                    R_ci = radius_i - overlap/2.0
                    R_cj = radius_j - overlap/2.0
                    
                    contact_idx = int(-1)
                    
                    for slot in range(2, max_contacts_per_particle):
                        test_idx = i * max_contacts_per_particle + slot
                        if test_idx < contact_states.shape[0] and contact_idx < 0:
                            test_contact = contact_states[test_idx]
                            if test_contact.particle_idx == j:
                                contact_idx = test_idx
                    
                    if contact_idx < 0:
                        for slot in range(2, max_contacts_per_particle):
                            test_idx = i * max_contacts_per_particle + slot
                            if test_idx < contact_states.shape[0] and contact_idx < 0:
                                test_contact = contact_states[test_idx]
                                if test_contact.active == 0:
                                    contact_idx = test_idx
                    
                    if contact_idx < 0 or contact_idx >= contact_states.shape[0]:
                        continue
                    
                    v_rel_particle = compute_relative_velocity(
                        v_i, particle_v[j],
                        omega_i, particle_omega[j],
                        R_ci, R_cj,
                        n_ij
                    )
                    
                    contact = contact_states[contact_idx]
                    if contact.particle_idx != j:
                        contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
                        contact.tangent_state.sliding = 0
                        contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
                        contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
                    contact.particle_idx = j
                    contact.active = 1
                    contact.normal = n_ij
                    
                    fn, ft = compute_contact_forces(
                        n=n_ij,
                        s_n=overlap,
                        v_rel=v_rel_particle,
                        contact=contact,
                        youngs_modulus=youngs_modulus,
                        boundary_youngs_modulus=boundary_youngs_modulus,
                        poisson_ratio=poisson_ratio,
                        mass_i=mass_i,
                        mass_j=particle_mass[j],
                        restitution=restitution,
                        boundary_friction_static=boundary_friction_static,
                        boundary_friction_dynamic=boundary_friction_dynamic,
                        particle_friction_static=particle_friction_static,
                        particle_friction_dynamic=particle_friction_dynamic,
                        eta=damping,
                        r_i=radius_i,
                        r_j=radius_j,
                        dt=dt,
                        use_jkr=use_jkr,
                        surface_energy=surface_energy
                    )
                    
                    wp.atomic_add(particle_f, i, fn + ft)
                    wp.atomic_add(particle_f, j, -(fn + ft))
                    
                    contact_point_i = -n_ij * R_ci
                    contact_point_j = n_ij * R_cj
                    wp.atomic_add(particle_torque, i, wp.cross(contact_point_i, ft))
                    wp.atomic_add(particle_torque, j, wp.cross(contact_point_j, -ft))
                    
                    Fn_mag = wp.length(fn)
                    omega_rel_i = omega_i - particle_omega[j]
                    omega_rel_normal_component = wp.dot(omega_rel_i, n_ij) * n_ij
                    omega_rel_tangent = omega_rel_i - omega_rel_normal_component
                    
                    Mr_i = linear_spring_rolling_resistance_torque(
                        omega_rel=omega_rel_tangent,
                        Rr=R_ci,
                        Fn_mag=Fn_mag,
                        E1=youngs_modulus,
                        E2=youngs_modulus,
                        L1=radius_i * 2.0,
                        mu_r=rolling_resistance,
                        dt=dt,
                        rK=tangential_stiffness_ratio,
                        state=contact.rolling_state,
                        L2=radius_j * 2.0
                    )
                    wp.atomic_add(particle_torque, i, Mr_i)
                    wp.atomic_add(particle_torque, j, -Mr_i)
                    
                    contact_states[contact_idx] = contact
        
        if x_i[2] < -half_width + search_radius:
            ghost_pos = wp.vec3(x_i[0], x_i[1], x_i[2] + periodic_width)
            ghost_neighbors = wp.hash_grid_query(grid, ghost_pos, search_radius)
            
            for j in ghost_neighbors:
                if j <= i or j >= num_particles:
                    continue
                
                dx = ghost_pos - particle_x[j]
                d = wp.length(dx)
                radius_j = particle_radii[j]
                sum_radii = radius_i + radius_j
                
                if d > 0.0 and d < sum_radii:
                    n_ij = dx / d
                    overlap = sum_radii - d
                    
                    R_ci = radius_i - overlap/2.0
                    R_cj = radius_j - overlap/2.0
                    
                    contact_idx = int(-1)
                    
                    for slot in range(2, max_contacts_per_particle):
                        test_idx = i * max_contacts_per_particle + slot
                        if test_idx < contact_states.shape[0] and contact_idx < 0:
                            test_contact = contact_states[test_idx]
                            if test_contact.particle_idx == j:
                                contact_idx = test_idx
                    
                    if contact_idx < 0:
                        for slot in range(2, max_contacts_per_particle):
                            test_idx = i * max_contacts_per_particle + slot
                            if test_idx < contact_states.shape[0] and contact_idx < 0:
                                test_contact = contact_states[test_idx]
                                if test_contact.active == 0:
                                    contact_idx = test_idx
                    
                    if contact_idx < 0 or contact_idx >= contact_states.shape[0]:
                        continue
                    
                    v_rel_particle = compute_relative_velocity(
                        v_i, particle_v[j],
                        omega_i, particle_omega[j],
                        R_ci, R_cj,
                        n_ij
                    )
                    
                    contact = contact_states[contact_idx]
                    if contact.particle_idx != j:
                        contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
                        contact.tangent_state.sliding = 0
                        contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
                        contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
                    contact.particle_idx = j
                    contact.active = 1
                    contact.normal = n_ij
                    
                    fn, ft = compute_contact_forces(
                        n=n_ij,
                        s_n=overlap,
                        v_rel=v_rel_particle,
                        contact=contact,
                        youngs_modulus=youngs_modulus,
                        boundary_youngs_modulus=boundary_youngs_modulus,
                        poisson_ratio=poisson_ratio,
                        mass_i=mass_i,
                        mass_j=particle_mass[j],
                        restitution=restitution,
                        boundary_friction_static=boundary_friction_static,
                        boundary_friction_dynamic=boundary_friction_dynamic,
                        particle_friction_static=particle_friction_static,
                        particle_friction_dynamic=particle_friction_dynamic,
                        eta=damping,
                        r_i=radius_i,
                        r_j=radius_j,
                        dt=dt,
                        use_jkr=use_jkr,
                        surface_energy=surface_energy
                    )
                    
                    wp.atomic_add(particle_f, i, fn + ft)
                    wp.atomic_add(particle_f, j, -(fn + ft))
                    
                    contact_point_i = -n_ij * R_ci
                    contact_point_j = n_ij * R_cj
                    wp.atomic_add(particle_torque, i, wp.cross(contact_point_i, ft))
                    wp.atomic_add(particle_torque, j, wp.cross(contact_point_j, -ft))
                    
                    Fn_mag = wp.length(fn)
                    omega_rel_i = omega_i - particle_omega[j]
                    omega_rel_normal_component = wp.dot(omega_rel_i, n_ij) * n_ij
                    omega_rel_tangent = omega_rel_i - omega_rel_normal_component
                    
                    Mr_i = linear_spring_rolling_resistance_torque(
                        omega_rel=omega_rel_tangent,
                        Rr=R_ci,
                        Fn_mag=Fn_mag,
                        E1=youngs_modulus,
                        E2=youngs_modulus,
                        L1=radius_i * 2.0,
                        mu_r=rolling_resistance,
                        dt=dt,
                        rK=tangential_stiffness_ratio,
                        state=contact.rolling_state,
                        L2=radius_j * 2.0
                    )
                    wp.atomic_add(particle_torque, i, Mr_i)
                    wp.atomic_add(particle_torque, j, -Mr_i)
                    
                    contact_states[contact_idx] = contact


@wp.kernel
def apply_mesh_forces(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    omega: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    particle_mass: wp.array(dtype=wp.float32),
    particle_radii: wp.array(dtype=wp.float32),
    mesh: wp.uint64,
    mesh_velocity: wp.vec3,
    mesh_omega: wp.vec3,
    mesh_center: wp.vec3,
    contact_states: wp.array(dtype=ContactState),
    num_particles: int,
    max_contacts_per_particle: int,
    youngs_modulus: float,
    boundary_youngs_modulus: float,
    poisson_ratio: float,
    boundary_friction_static: float,
    boundary_friction_dynamic: float,
    restitution: float,
    damping: float,
    rolling_resistance: float,
    tangential_stiffness_ratio: float,
    dt: float,
    use_jkr: int = 0,
    surface_energy: float = 0.0
):
    tid = wp.tid()
    if tid >= num_particles:
        return

    pos = x[tid]
    vel = v[tid]
    radius = particle_radii[tid]
    mass = particle_mass[tid]
    omega_p = omega[tid]

    # Multi-point collision detection for non-convex meshes
    # Sample multiple points around the particle to better detect complex geometry
    max_dist = radius * 2.5
    best_overlap = 0.0
    best_normal = wp.vec3(0.0, 1.0, 0.0)
    best_contact_point = pos
    has_collision = False
    
    # Check center point
    query_center = wp.mesh_query_point(mesh, pos, max_dist)
    if query_center.result:
        p_center = wp.mesh_eval_position(mesh, query_center.face, query_center.u, query_center.v)
        delta_center = pos - p_center
        dist_center = wp.length(delta_center)
        
        if dist_center < radius:
            overlap_center = radius - dist_center
            if overlap_center > best_overlap:
                best_overlap = overlap_center
                best_normal = wp.normalize(delta_center)
                best_contact_point = p_center
                has_collision = True
    
    # Check additional sample points around particle (6 points in a circle around center)
    sample_offset = radius * 0.3  # Sample points at 30% of radius from center
    for i in range(6):
        angle = float(i) * wp.pi * 2.0 / 6.0
        offset_x = sample_offset * wp.cos(angle)
        offset_z = sample_offset * wp.sin(angle)
        sample_pos = wp.vec3(pos[0] + offset_x, pos[1], pos[2] + offset_z)
        
        query_sample = wp.mesh_query_point(mesh, sample_pos, max_dist)
        if query_sample.result:
            p_sample = wp.mesh_eval_position(mesh, query_sample.face, query_sample.u, query_sample.v)
            delta_sample = sample_pos - p_sample
            dist_sample = wp.length(delta_sample)
            
            # Effective radius for this sample point (distance from particle center)
            sample_radius = wp.length(sample_pos - pos) + radius * 0.7  # Conservative radius
            
            if dist_sample < sample_radius:
                overlap_sample = sample_radius - dist_sample
                if overlap_sample > best_overlap:
                    best_overlap = overlap_sample
                    best_normal = wp.normalize(delta_sample)
                    best_contact_point = p_sample
                    has_collision = True

    if has_collision and best_overlap > 0.0:
        contact_idx = tid * max_contacts_per_particle + 1
        if contact_idx >= contact_states.shape[0]:
            return

        contact = contact_states[contact_idx]
        # Reset tangential state if this is a new mesh contact (was previously inactive)
        if contact.active == 0:
            contact.tangent_state.s_tau = wp.vec3(0.0, 0.0, 0.0)
            contact.tangent_state.sliding = 0
            contact.tangent_state.n_prev = wp.vec3(0.0, 0.0, 0.0)
            contact.rolling_state.Mr = wp.vec3(0.0, 0.0, 0.0)
        contact.particle_idx = -1
        contact.active = 1
        contact.normal = best_normal
        
        contact_point = best_contact_point + (best_normal * 0.5 * best_overlap)
        relative_pos = contact_point - mesh_center
        mesh_point_vel = mesh_velocity + wp.cross(mesh_omega, relative_pos)
        R_c = radius - best_overlap/2.0
        v_rel = compute_relative_velocity(vel, mesh_point_vel, omega_p, mesh_omega, R_c, R_c, best_normal)

        fn, ft = compute_contact_forces(
            n=best_normal,
            s_n=best_overlap,
            v_rel=v_rel,
            contact=contact,
            youngs_modulus=youngs_modulus,
            boundary_youngs_modulus=boundary_youngs_modulus,
            poisson_ratio=poisson_ratio,
            mass_i=mass,
            mass_j=-1.0,
            restitution=restitution,
            boundary_friction_static=boundary_friction_static,
            boundary_friction_dynamic=boundary_friction_dynamic,
            particle_friction_static=boundary_friction_static,
            particle_friction_dynamic=boundary_friction_dynamic,
            eta=damping,
            r_i=radius,
            r_j=-1.0,
            dt=dt,
            use_jkr=use_jkr,
            surface_energy=surface_energy
        )

        wp.atomic_add(f, tid, fn + ft)
        contact_point_rel = -best_normal * R_c
        wp.atomic_add(torque, tid, wp.cross(contact_point_rel, ft))

        Fn_mag = wp.length(fn)
        
        omega_rel_mesh = omega_p - mesh_omega
        omega_rel_normal_component = wp.dot(omega_rel_mesh, best_normal) * best_normal
        omega_rel_tangent = omega_rel_mesh - omega_rel_normal_component
        
        Mr = linear_spring_rolling_resistance_torque(
            omega_rel=omega_rel_tangent,
            Rr=R_c,
            Fn_mag=Fn_mag,
            E1=youngs_modulus,
            E2=boundary_youngs_modulus,
            L1=radius * 2.0,
            mu_r=rolling_resistance,
            dt=dt,
            rK=tangential_stiffness_ratio,
            state=contact.rolling_state,
            L2=-1.0
        )
        wp.atomic_add(torque, tid, Mr)
        
        contact_states[contact_idx] = contact


@wp.kernel
def clear_inactive_contacts(
    contact_states: wp.array(dtype=ContactState),
    num_particles: int,
    max_contacts_per_particle: int
):
    """Clear inactive particle-particle contacts to free up slots."""
    tid = wp.tid()
    if tid >= num_particles:
        return
    
    for slot in range(2, max_contacts_per_particle):
        contact_idx = tid * max_contacts_per_particle + slot
        if contact_idx < contact_states.shape[0]:
            contact = contact_states[contact_idx]
            if contact.active == 1:
                contact.active = 0
                contact_states[contact_idx] = contact


def calculate_rayleigh_time(radius, density, youngs_modulus, poisson_ratio):
    """Calculate the Rayleigh time for wave propagation through a solid particle."""
    shear_modulus = youngs_modulus / (2 * (1 + poisson_ratio))
    rayleigh_time = np.pi * radius * np.sqrt(density / shear_modulus) / (0.1631 * poisson_ratio + 0.8766)
    return rayleigh_time