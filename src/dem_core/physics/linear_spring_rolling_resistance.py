import warp as wp

@wp.struct
class RollingContactState:
    """Rolling contact state for tracking rolling resistance moment history."""
    Mr: wp.vec3

    def __init__(self):
        self.Mr = wp.vec3(0.0, 0.0, 0.0)

@wp.func
def get_rolling_radius(r1: float, r2: float = -1.0) -> float:
    """Calculate rolling radius according to equation 2.34:
    1/Rr = 1/r1 + 1/r2  for particle-particle contact
    1/Rr = 1/r          for particle-boundary contact
    
    Args:
        r1: Rolling radius of first particle
        r2: Rolling radius of second particle (-1 for boundary contact)
    """
    if r2 < 0.0:  # Particle-boundary contact
        return r1
    else:  # Particle-particle contact
        return 1.0 / (1.0/r1 + 1.0/r2)

@wp.func
def get_rolling_stiffness(Kt: float, Rr: float) -> float:
    """Calculate rolling stiffness according to equation 2.33:
    Kr = Rr² * Kt
    
    Args:
        Kt: Tangential stiffness
        Rr: Rolling radius
    """
    return Rr * Rr * Kt

@wp.func
def get_tangential_stiffness(E1: float, E2: float, L1: float, rK: float, L2: float = -1.0) -> float:
    """Calculate tangential stiffness according to equation 2.19:
    Kτ = rK * K_nl
    where K_nl is the loading normal stiffness
    
    Args:
        E1: Young's modulus of first particle
        E2: Young's modulus of second particle/boundary
        L1: Size of first particle
        rK: Tangential stiffness ratio
        L2: Size of second particle (-1 for boundary contact)
    """
    K_nl = get_equivalent_normal_loading_stiffness(E1, E2, L1, L2)
    return rK * K_nl

@wp.func
def linear_spring_rolling_resistance_torque(
    omega_rel: wp.vec3,
    Rr: float,
    Fn_mag: float,
    E1: float,
    E2: float,
    L1: float,
    mu_r: float,
    dt: float,
    rK: float,
    state: RollingContactState,
    L2: float = -1.0
) -> wp.vec3:
    """Calculate rolling resistance torque using linear spring model with limit."""
    if Fn_mag < 1e-10:
        state.Mr = wp.vec3(0.0, 0.0, 0.0)
        return wp.vec3(0.0, 0.0, 0.0)

    Kt = get_tangential_stiffness(E1, E2, L1, rK, L2)
    Kr = get_rolling_stiffness(Kt, Rr)
    
    Mr_elastic = state.Mr - Kr * omega_rel * dt
    Mr_lim = mu_r * Rr * Fn_mag
    
    Mr_elastic_mag = wp.length(Mr_elastic)
    
    if Mr_elastic_mag < 1e-10:
        state.Mr = wp.vec3(0.0, 0.0, 0.0)
        return wp.vec3(0.0, 0.0, 0.0)
    
    Mr_mag = wp.min(Mr_elastic_mag, Mr_lim)
    Mr = (Mr_elastic / Mr_elastic_mag) * Mr_mag
    
    state.Mr = Mr
    
    return Mr

@wp.func
def get_normal_loading_stiffness(E: float, L: float) -> float:
    """Calculate normal loading stiffness according to equations 2.5 and 2.6:
    K_nl = E * L
    
    Args:
        E: Young's modulus
        L: Particle size
    """
    return E * L

@wp.func
def get_equivalent_normal_loading_stiffness(
    E1: float,
    E2: float,
    L1: float,
    L2: float = -1.0
) -> float:
    """Calculate equivalent normal loading stiffness according to equation 2.3:
    1/K_nl = 1/K_nl,p1 + 1/K_nl,p2  for particle-particle contact
    1/K_nl = 1/K_nl,p + 1/K_nl,b    for particle-boundary contact
    
    Args:
        E1: Young's modulus of first particle
        E2: Young's modulus of second particle/boundary
        L1: Size of first particle
        L2: Size of second particle (-1 for boundary contact)
    """
    K1 = get_normal_loading_stiffness(E1, L1)
    
    if L2 < 0.0:  # Particle-boundary contact
        K2 = get_normal_loading_stiffness(E2, L1)
    else:  # Particle-particle contact
        K2 = get_normal_loading_stiffness(E2, L2)
    
    return 1.0 / (1.0/K1 + 1.0/K2)

@wp.func
def get_normal_unloading_stiffness(K_nl: float, epsilon: float) -> float:
    """Calculate normal unloading stiffness according to equation 2.4:
    K_nu = K_nl / ε²
    
    Args:
        K_nl: Normal loading stiffness
        epsilon: Coefficient of restitution (ε)
    """
    return K_nl / (epsilon * epsilon)