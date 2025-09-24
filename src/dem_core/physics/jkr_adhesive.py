import warp as wp
import numpy as np

@wp.func
def solve_contact_radius_jkr(
    delta_n: float,     # Normal overlap (s_n)
    R_bar: float,       # Effective radius (R*)
    E_star: float,      # Effective Young's modulus
    nu: float,          # Poisson's ratio
    gamma: float        # Surface energy (Γ)
) -> float:
    """Solve for contact radius 'a' using the analytical quartic formula solution.
    
    Args:
        delta_n: Normal overlap
        R_bar: Effective radius
        E_star: Effective Young's modulus  
        nu: Poisson's ratio
        gamma: Surface energy
        
    Returns:
        Contact radius 'a'
    """
    
    # Calculate coefficients
    c0 = R_bar * R_bar * delta_n * delta_n
    c1 = -8.0 * (1.0 - nu * nu) * wp.pi * gamma * R_bar * R_bar / E_star
    c2 = -2.0 * R_bar * delta_n
    
    # Calculate intermediate values
    P = -c2 * c2 / 12.0 - c0
    Q = -c2 * c2 * c2 / 108.0 + c0 * c2 / 3.0 - c1 * c1 / 8.0
    
    s = float(0.0)

    if wp.abs(P) < 1e-12:  # P ≈ 0
        s = -5.0 * c2 / 6.0 - wp.pow(Q, 1.0/3.0)
    else:
        discriminant = Q * Q / 4.0 + P * P * P / 27.0        
        sqrt_disc = wp.sqrt(discriminant)
        U_arg = -Q / 2.0 + sqrt_disc
        U = wp.pow(U_arg, 1.0/3.0)
        s = -5.0 * c2 / 6.0 + U - P / (3.0 * U)

    # Calculate w and lambda
    w = wp.sqrt(c2 + 2.0 * s)
    if wp.abs(w) < 1e-12:
        return 0.0  # Avoid division by zero
        
    lambda_val = c1 / (2.0 * w)
    a = 0.5 * (w + wp.sqrt(w * w - 4.0 * (c2 + s + lambda_val)))
    
    return wp.max(a, 0.0)

@wp.func
def jkr_adhesive_force(
    delta_n: float,     # Normal overlap
    R_star: float,      # Effective radius
    E_star: float,      # Effective Young's modulus
    nu: float,          # Poisson's ratio
    gamma: float        # Surface energy
) -> float:
    """Calculate JKR adhesive force component.
    
    Args:
        delta_n: Normal overlap
        R_star: Effective radius
        E_star: Effective Young's modulus
        nu: Poisson's ratio
        gamma: Surface energy
        
    Returns:
        Adhesive force magnitude (always attractive, so negative)
    """
    if delta_n <= 0.0 or gamma <= 0.0:
        return 0.0
        
    # Solve for contact radius using quartic formula
    a = solve_contact_radius_jkr(delta_n, R_star, E_star, nu, gamma)
    
    if a <= 0.0:
        return 0.0
    
    # Calculate adhesive force: F_n,adh = sqrt(8π * Γ * E* * a³)
    F_adh = wp.sqrt(8.0 * wp.pi * gamma * E_star * a * a * a)
    
    return -F_adh  # Negative because it's attractive

@wp.func
def jkr_corrected_elastic_force(
    delta_n: float,     # Normal overlap
    R_star: float,      # Effective radius
    E_star: float,      # Effective Young's modulus
    nu: float,          # Poisson's ratio
    gamma: float        # Surface energy
) -> float:
    """Calculate JKR corrected elastic force component.
    
    Args:
        delta_n: Normal overlap
        R_star: Effective radius
        E_star: Effective Young's modulus
        nu: Poisson's ratio
        gamma: Surface energy
        
    Returns:
        Corrected elastic force magnitude
    """
    if delta_n <= 0.0:
        return 0.0
        
    # Solve for contact radius using quartic formula
    a = solve_contact_radius_jkr(delta_n, R_star, E_star, nu, gamma)
    
    if a <= 0.0:
        return 0.0
    
    # Calculate corrected elastic force: F_n,e = 4E*a³/(3R*)
    F_elastic = 4.0 * E_star * a * a * a / (3.0 * R_star)
    
    return F_elastic 