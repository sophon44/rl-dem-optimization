import warp as wp
import numpy as np
from .jkr_adhesive import jkr_adhesive_force, jkr_corrected_elastic_force

@wp.func
def get_equivalent_young_modulus(E1: float, E2: float, v1: float, v2: float) -> float:
    """Calculate reduced Young's modulus according to equation 2.14:
    1/E* = (1-v1²)/E1 + (1-v2²)/E2
    
    Args:
        E1, E2: Young's moduli of the contacting bodies
        v1, v2: Respective Poisson's ratios
    """
    return 1.0 / ((1.0 - v1*v1)/E1 + (1.0 - v2*v2)/E2)

@wp.func
def get_equivalent_radius(L1: float, L2: float = -1.0) -> float:
    """Calculate effective radius according to equation 2.15:
    1/R* = 2/L1 + 2/L2  for particle-particle collision
    1/R* = 2/L          for particle-boundary collision
    
    Args:
        L1: Size of first particle
        L2: Size of second particle (-1 for boundary collision)
    """
    if L2 < 0.0:  # Particle-boundary collision
        return L1/2.0
    else:  # Particle-particle collision
        return 1.0 / (2.0/L1 + 2.0/L2)

@wp.func
def get_equivalent_mass(m1: float, m2: float = -1.0) -> float:
    """Calculate effective mass m* according to equation 2.10:
    1/m* = 1/m1 + 1/m2  for particle-particle contact
    1/m* = 1/m         for particle-boundary contact
    
    Args:
        m1: Mass of first particle
        m2: Mass of second particle (-1 for boundary contact)
    """
    if m2 < 0.0:  # Boundary contact
        return m1
    else:  # Particle-particle contact
        return 1.0 / (1.0/m1 + 1.0/m2)

@wp.func
def get_hertzian_stiffness(E_star: float, R_star: float) -> float:
    """Calculate Hertzian stiffness coefficient according to equation 2.13:
    k̂H = (4/3) * E* * √R*
    
    Args:
        E_star: Equivalent Young's modulus
        R_star: Equivalent radius
    """
    return (4.0/3.0) * E_star * wp.sqrt(R_star)

@wp.func
def get_hertzian_damping_ratio(eta: float) -> float:
    """Calculate Hertzian damping ratio according to equation 2.17:
    ηH = √5/2 * η
    
    Args:
        eta: Linear damping ratio (from eq. 2.11)
    """
    return wp.sqrt(5.0)/2.0 * eta

@wp.func
def get_hertzian_damping_coefficient(
    eta: float,
    m_star: float,
    k_H: float
) -> float:
    """Calculate Hertzian damping coefficient according to equation 2.16:    
    Args:
        eta: Linear damping ratio
        m_star: Effective mass
        k_H: Hertzian stiffness coefficient
    """
    eta_H = get_hertzian_damping_ratio(eta)  # First get ηH from eq. 2.17
    return 2.0 * eta_H * wp.sqrt(m_star * k_H)  # Then use eq. 2.16

@wp.func
def hertzian_normal_force(
    n: wp.vec3,
    s_n: float,
    s_n_dot: float,
    E_star: float,
    R_star: float,
    m_star: float,
    eta: float,
    use_jkr: int = 0,
    surface_energy: float = 0.0,
    poisson_ratio: float = 0.3
) -> wp.vec3:
    """Calculate normal force according to equation 2.12 with optional JKR adhesion model:
    Fn = k̂H * sn^(3/2) + ĈH * sn^(1/4) * ṡn
    
    With optional JKR adhesive model:
    Fn = F_elastic_corrected + F_damping + F_adhesive
    """
    if s_n <= 0.0:
        return wp.vec3(0.0, 0.0, 0.0)
        
    F_elastic = float(0.0)
    F_damping = float(0.0)
    F_adhesive = float(0.0)
    
    if use_jkr == 1 and surface_energy > 0.0:
        F_elastic = jkr_corrected_elastic_force(s_n, R_star, E_star, poisson_ratio, surface_energy)
        F_adhesive = jkr_adhesive_force(s_n, R_star, E_star, poisson_ratio, surface_energy)
        
        k_H = get_hertzian_stiffness(E_star, R_star)
        C_H = get_hertzian_damping_coefficient(eta, m_star, k_H)
        F_damping = C_H * s_n**(1.0/4.0) * s_n_dot
    else:
        k_H = get_hertzian_stiffness(E_star, R_star)
        C_H = get_hertzian_damping_coefficient(eta, m_star, k_H)
        
        F_elastic = k_H * s_n**(3.0/2.0)
        F_damping = C_H * s_n**(1.0/4.0) * s_n_dot
    
    Fn = F_elastic + F_damping + F_adhesive
    
    if use_jkr == 1 and surface_energy > 0.0:
        # Allow adhesive forces but prevent excessive attraction
        min_force = -2.0 * wp.abs(F_adhesive)  # Limit to twice the adhesive force magnitude
        Fn = wp.max(Fn, min_force)
    else:
        Fn = wp.max(Fn, 0.0)

    return n * Fn