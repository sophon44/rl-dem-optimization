import warp as wp

@wp.struct
class TangentContactState:
    s_tau: wp.vec3
    sliding: wp.int32
    n_prev: wp.vec3

    def __init__(self):
        self.s_tau = wp.vec3(0.0, 0.0, 0.0)
        self.sliding = 0
        self.n_prev = wp.vec3(0.0, 0.0, 0.0)

@wp.func
def get_zeta(s_tau_mag: float, s_tau_max: float) -> float:
    """Calculate ζ according to equation 2.24:
    ζ = 1 - min(|sτ|,sτ,max)/sτ,max
    """
    return 1.0 - wp.min(s_tau_mag, s_tau_max) / s_tau_max

@wp.func
def get_s_tau_max(mu: float, v1: float, v2: float, s_n: float) -> float:
    """Calculate maximum tangential displacement according to equation 2.26:
    sτ,max = μ((1-v1)/(2-v1) + (1-v2)/(2-v2))^(-1) * sn
    
    Args:
        mu: Friction coefficient
        v1, v2: Poisson's ratios of the contacting bodies
        s_n: Normal overlap
    """
    term1 = (1.0 - v1) / (2.0 - v1)
    term2 = (1.0 - v2) / (2.0 - v2)
    return mu * s_n / (term1 + term2)

@wp.func
def get_eta_tau(e: float) -> float:
    """Calculate tangential damping ratio according to equation 2.25:
    ητ = -ln(e)/√(ln²(e) + π²)
    
    Args:
        e: Coefficient of restitution
    """
    ln_e = wp.log(e)
    return -ln_e / wp.sqrt(ln_e * ln_e + wp.pi * wp.pi)

@wp.func
def mindlin_tangential_force(
    n: wp.vec3,
    vt: wp.vec3,
    Fn_mag: float,
    mu_s: float,
    mu_d: float,
    m_star: float,
    e: float,
    E1: float,
    E2: float,
    v1: float,
    v2: float,
    R_star: float,
    s_n: float,
    dt: float,
    state: TangentContactState
) -> wp.vec3:
    """Calculate tangential force using the Mindlin-Deresiewicz contact law."""

    if Fn_mag <= 1.0e-10:
        state.sliding = 0
        state.s_tau = wp.vec3(0.0, 0.0, 0.0)
        state.n_prev = wp.vec3(0.0, 0.0, 0.0)
        return wp.vec3(0.0, 0.0, 0.0)

    s_tau = state.s_tau
    prev_n = state.n_prev
    if wp.length(prev_n) > 0.0:
        s_tau = s_tau - n * wp.dot(n, s_tau)
    else:
        s_tau = wp.vec3(0.0, 0.0, 0.0)

    delta_s = vt * dt
    s_tau = s_tau + delta_s
    s_tau = s_tau - n * wp.dot(n, s_tau)

    G1 = E1 / (2.0 * (1.0 + v1))
    G2 = E2 / (2.0 * (1.0 + v2))
    G1 = wp.max(G1, 1.0e-12)
    G2 = wp.max(G2, 1.0e-12)
    denom = (2.0 - v1) / G1 + (2.0 - v2) / G2
    denom = wp.max(denom, 1.0e-12)
    G_star = 1.0 / denom

    overlap = wp.max(s_n, 0.0)
    a = wp.sqrt(wp.max(R_star * overlap, 0.0))
    k_t = 8.0 * G_star * a

    if k_t <= 0.0:
        state.s_tau = wp.vec3(0.0, 0.0, 0.0)
        state.n_prev = n
        state.sliding = 0
        return wp.vec3(0.0, 0.0, 0.0)

    F_tau_elastic = -s_tau * k_t
    F_tau_mag = wp.length(F_tau_elastic)
    F_tau_limit = mu_s * Fn_mag

    vt_mag = wp.length(vt)
    tangent_dir = wp.vec3(0.0, 0.0, 0.0)
    if F_tau_mag > 1.0e-12:
        tangent_dir = F_tau_elastic / F_tau_mag
    elif vt_mag > 1.0e-12:
        tangent_dir = -vt / vt_mag

    F_tau = F_tau_elastic
    if F_tau_mag > F_tau_limit:
        state.sliding = 1
        slip_limit = mu_d * Fn_mag
        F_tau = tangent_dir * slip_limit
        s_tau = -F_tau / k_t
    else:
        state.sliding = 0
        slip_limit = mu_d * Fn_mag

    eta_tau = get_eta_tau(e)
    if vt_mag > 1.0e-12:
        c_tau = 2.0 * eta_tau * wp.sqrt(m_star * k_t)
        damping_force = -c_tau * vt
        F_tau += damping_force
        if state.sliding == 1:
            F_tau_mag = wp.length(F_tau)
            if F_tau_mag > slip_limit and F_tau_mag > 1.0e-12:
                F_tau = F_tau / F_tau_mag * slip_limit

    state.s_tau = s_tau
    state.n_prev = n

    return F_tau
