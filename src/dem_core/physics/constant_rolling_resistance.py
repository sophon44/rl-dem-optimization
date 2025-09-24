import warp as wp

@wp.func
def constant_rolling_resistance_torque(
    omega: wp.vec3,
    rolling_radius: float,
    Fn_mag: float,
    mu_r: float 
) -> wp.vec3:
    """Calculate rolling resistance torque according to Mr = -μr|r|Fn ω/|ω|
    
    Args:
        omega: Angular velocity vector
        rolling_radius: Particle rolling radius, i.e. magnitude of the vector joining the centroid of the particle and the contact point
        Fn_mag: Magnitude of normal force
        mu_r: Rolling resistance coefficient
    
    Returns:
        Rolling resistance torque vector
    """
    omega_mag = wp.length(omega)
    
    # Return zero torque if angular velocity is zero
    if omega_mag < 1e-10:
        return wp.vec3(0.0, 0.0, 0.0)
    
    # Calculate unit vector in direction of angular velocity
    omega_unit = omega / omega_mag
    
    # Calculate rolling resistance torque
    # Negative sign ensures it opposes motion
    return -mu_r * rolling_radius * Fn_mag * omega_unit



